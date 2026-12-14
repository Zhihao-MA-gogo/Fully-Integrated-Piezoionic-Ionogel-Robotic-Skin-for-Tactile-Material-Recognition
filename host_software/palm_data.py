"""CSV input and traceable key-frame suggestions for physical PAD01..PAD64."""
from dataclasses import dataclass, field
from pathlib import Path
import csv
import hashlib
import re
import numpy as np


class DataError(ValueError):
    pass


class MappingRequired(DataError):
    pass


@dataclass
class Recording:
    times: np.ndarray
    frame_ids: np.ndarray
    values: np.ndarray
    kind: str
    metadata: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    source_hash: str = ''
    channel_order: str = 'physical'
    demo: bool = False

    @property
    def present(self):
        return np.isfinite(self.values).any(axis=0)

    def delta(self, start=0, stop=40):
        if self.kind == 'delta':
            return self.values.copy(), {'method': 'recorded_delta', 'reference': self.metadata.get('Reference Frame ID', [])}
        if not 0 <= start < stop <= len(self.times):
            raise DataError('The reference interval must be within the recording, with the start no later than the end.')
        segment=self.values[start:stop]
        count=np.isfinite(segment).sum(axis=0)
        if np.any(self.present & (count==0)):
            raise DataError('A connected channel has no data in this reference interval. Select a different interval.')
        reference=np.divide(np.nansum(segment,axis=0),count,out=np.full(64,np.nan),where=count>0)
        return self.values-reference, {'method':'mean_reference','rows_1based':[start+1,stop],
                                     'reference_V':[None if not np.isfinite(x) else float(x) for x in reference]}


def _meta_value(meta,key,default=''):
    return meta.get(key,[default])[0] if meta.get(key) else default


def load_csv(path, channel_order='auto'):
    path=Path(path)
    payload=path.read_bytes()
    try:
        text=payload.decode('utf-8-sig')
    except UnicodeDecodeError:
        try:
            text=payload.decode('gb18030')
        except UnicodeDecodeError as exc:
            raise DataError('Unrecognized CSV encoding. Save the file as UTF-8 CSV.') from exc
    rows=list(csv.reader(text.splitlines()))
    metadata={}
    header=None
    for row_number,row in enumerate(rows):
        if not row or not any(cell.strip() for cell in row):
            continue
        clean=[cell.strip() for cell in row]
        if 'frame_id' in clean and any(re.match(r'Pad\d+',x,re.I) for x in clean):
            header=clean; begin=row_number+1; break
        metadata[clean[0]]=clean[1:]
    if header is None:
        raise DataError('No continuous-recording header found. Import a CSV containing frame_id and Pad*_delta_V or Pad*_value.')
    if len(set(header))!=len(header):
        raise DataError('Duplicate CSV column names prevent channel identification.')
    columns={family:{} for family in ('delta','value','raw')}
    for index,name in enumerate(header):
        match=re.fullmatch(r'Pad0*(\d+)(?:_R\d+C\d+)?_(delta_V|value|raw)',name,re.I)
        if match:
            pad=int(match[1]); family='delta' if match[2].lower()=='delta_v' else match[2].lower()
            if not 1<=pad<=64 or pad-1 in columns[family]:
                raise DataError('CSV channel numbers are duplicated or outside 1–64.')
            columns[family][pad-1]=index
    family=next((name for name in ('delta','value','raw') if columns[name]),None)
    if family is None:
        raise DataError('No supported PAD data columns found.')
    if channel_order=='auto':
        if _meta_value(metadata,'Layout').startswith('Palm64'):
            channel_order='physical'
        else:
            raise MappingRequired('The file has no palm mapping marker. Confirm the meaning of its PAD columns.')
    if channel_order not in ('physical','legacy_stream'):
        raise DataError('Unsupported channel mapping.')
    source_columns=columns[family]
    output_columns={pad:src for pad,src in source_columns.items()}
    if channel_order=='legacy_stream':
        output_columns={physical:source_columns[wire]
                        for physical in range(64)
                        if (wire:=(7-physical%8)*8+physical//8) in source_columns}
    id_column=header.index('frame_id')
    time_column=header.index('time_s') if 'time_s' in header else None
    values=[]; times=[]; ids=[]; blank_cells=0
    for row_number,row in enumerate(rows[begin:],begin+1):
        if not row or not any(cell.strip() for cell in row):
            continue
        if len(row)!=len(header):
            raise DataError(f'Column count mismatch on row {row_number}; the recording may be incomplete or the file damaged.')
        try:
            frame=int(row[id_column])
            if frame<0:
                raise ValueError
            timestamp=float(row[time_column]) if time_column is not None else 0.0
            if not np.isfinite(timestamp):
                raise ValueError
            data=np.full(64,np.nan)
            for pad,index in output_columns.items():
                cell=row[index].strip()
                if not cell or cell.lower() in ('nan','na'):
                    blank_cells+=1
                    continue
                value=float(cell)
                if not np.isfinite(value):
                    raise ValueError
                data[pad]=value
        except (ValueError,OverflowError) as exc:
            raise DataError(f'Invalid frame ID, timestamp, or value on row {row_number}.') from exc
        if not np.isfinite(data).any():
            raise DataError(f'All channels are missing on row {row_number}.')
        ids.append(frame); times.append(timestamp); values.append(data)
    if not values:
        raise DataError('The file contains no valid data frames.')
    ids=np.asarray(ids,dtype=np.int64); times=np.asarray(times,float); values=np.asarray(values,float)
    warnings=[]
    if time_column is None:
        steps=np.diff(ids)
        steps=np.where(steps<0,steps+65536,steps)
        if np.any((steps<=0)|(steps>32768)):
            raise DataError('time_s is missing and frame IDs repeat or reset; a unique time axis cannot be recovered.')
        times=np.r_[0,np.cumsum(steps)*0.025]
        warnings.append('No timestamps: time is estimated from frame IDs and the nominal 25 ms interval, not measured.')
    elif np.any(np.diff(times)<0):
        raise DataError('time_s decreases. The file may combine separate recordings; import them separately.')
    elif np.any(np.diff(times)==0):
        warnings.append('Duplicate host timestamps found; all frames are retained in file order.')
    if len(np.unique(ids))!=len(ids):
        warnings.append('Frame IDs repeat or wrap. Use record indices and timestamps to identify frames.')
    gaps=(np.diff(ids)-1)%65536
    if np.any(gaps):
        warnings.append(f'Detected {int(np.count_nonzero(gaps))} frame-ID discontinuities; no frames are filled or interpolated.')
    missing=64-len(output_columns)
    if missing:
        warnings.append(f'Only {64-missing}/64 PADs are present; missing channels are gray, not zero-filled.')
    if blank_cells:
        warnings.append(f'{blank_cells} missing data points are shown in gray, not zero-filled.')
    if family=='delta':
        kind='delta'
    else:
        unit=_meta_value(metadata,'Unit').lower()
        raw_adc=family=='raw' or unit in ('adc code','adc\u7801','code')
        if raw_adc:
            input_range=_meta_value(metadata,'Input Range')
            match=re.search(r'(5|10)\s*v',input_range,re.I)
            if not match:
                raise DataError('ADC data require a valid Input Range (±5 V or ±10 V) for voltage conversion.')
            values*=float(match[1])/32768
            if family=='raw' and _meta_value(metadata,'Signal Inverted').lower()=='true':
                values*=-1
        elif unit not in ('v','voltage','\u7535\u538b'):
            raise DataError('Processed values have no explicit Unit and cannot be identified as voltage. Import the original acquisition CSV.')
        kind='delta' if family=='value' and _meta_value(metadata,'Baseline Subtracted').lower()=='true' else 'voltage'
        if kind=='delta':
            warnings.append('Using baseline-subtracted voltage as ΔV without subtracting the baseline again.')
    return Recording(times,ids,values,kind,metadata,warnings,hashlib.sha256(payload).hexdigest(),channel_order,
                     _meta_value(metadata,'Synthetic').lower()=='true')


def activity(delta):
    count=np.isfinite(delta).sum(axis=1)
    return np.sqrt(np.divide(np.nansum(delta**2,axis=1),count,out=np.zeros(len(delta)),where=count>0))


def recommend_frames(delta,times,count=6):
    """Reviewable heuristic candidates, not annotated grasp phases."""
    n=len(times); target=min(max(2,int(count)),n)
    if n==1:
        return [(0,'Only frame')]
    rms=activity(delta)
    if np.max(rms)-np.min(rms)<1e-12:
        return [(int(i),'Uniform sampling (no clear signal change)') for i in np.unique(np.linspace(0,n-1,target).round().astype(int))]
    candidates={}
    def add(i,reason):
        i=int(i)
        if i in candidates:
            candidates[i]+=' / '+reason
        else:
            candidates[i]=reason
    add(0,'Start'); add(n-1,'Last frame')
    peak=int(np.argmax(rms))
    if len(candidates)<target:
        add(peak,'Global response peak (RMS)')
    baseline_n=min(max(1,int(n*.1)),max(1,int(np.searchsorted(times,times[0]+1.0))))
    base=rms[:baseline_n]
    level=np.median(base); mad=np.median(np.abs(base-level))*1.4826
    threshold=level+max(6*mad,.08*(float(np.max(rms))-level),1e-9)
    onset=None
    for i in range(baseline_n,max(baseline_n,n-2)):
        if np.all(rms[i:i+3]>threshold):
            onset=i; break
    if onset is not None and len(candidates)<target:
        add(onset,'Estimated response onset')
    steps=np.diff(times)
    changes=activity(np.diff(delta,axis=0))
    rate=np.divide(changes,steps,out=np.zeros_like(changes),where=steps>1e-9)
    if len(candidates)<target and np.max(rate)>0:
        add(int(np.argmax(rate))+1,'Fastest spatial response change')
    recovery=next((i for i in range(peak+1,n-2) if np.all(rms[i:i+3]<=threshold)),None)
    if recovery is not None and len(candidates)<target:
        add(recovery,'Estimated return near threshold')
    # Fill by the largest uncovered time/index gap, keeping frames spread out.
    while len(candidates)<target:
        selected=np.array(sorted(candidates))
        distance=np.min(np.abs(np.arange(n)[:,None]-selected[None,:]),axis=1)
        index=int(np.argmax(distance))
        add(index,'Additional frame')
    return sorted(candidates.items())


def demo_recording():
    """Clearly synthetic data for software demonstration only."""
    n=481; times=np.arange(n)*.025
    pads=np.arange(64)
    profile=np.exp(-((pads-18)/8)**2)+.7*np.exp(-((pads-46)/6)**2)
    envelope=np.clip((times-2)/2,0,1)*np.clip((10-times)/2,0,1)
    squeeze=1+.35*np.exp(-((times-6)/.45)**2)
    values=.6*envelope[:,None]*squeeze[:,None]*profile
    values-=.08*np.exp(-((times[:,None]-9.5)/.5)**2)*np.exp(-((pads-5)/4)**2)
    return Recording(times,np.arange(400,400+n),values,'delta',{'Synthetic':['True']},
                     ['Demo data are synthetic and are intended only for software checks.'],'synthetic-demo','physical',True)
