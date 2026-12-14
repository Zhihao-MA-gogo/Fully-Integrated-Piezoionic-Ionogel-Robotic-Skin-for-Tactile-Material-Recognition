"""Matplotlib-only spatial rendering and editable vector exports."""
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                     'font.size':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.6,
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
ROOT=Path(__file__).resolve().parent
LAYOUT=json.loads((ROOT/'palm_layout.json').read_text(encoding='utf-8'))
POINTS=np.array([(p['x'],p['y']) for p in LAYOUT['pads']])
OUTLINE=np.array(LAYOUT['outline'])


@dataclass
class PlotOptions:
    peak: float = 1.0
    rotation: int = 90
    cmap: str = 'RdBu_r'
    outline: bool = True
    colorbar: bool = True
    transparent: bool = False
    show_time: bool = False
    width_mm: float = 89.0


def rotate(points,degrees):
    if degrees not in (0,90,180,270):
        raise ValueError('Rotation must be a multiple of 90 degrees')
    x,y=points.T
    return np.array(((x,y),(-y,x),(-x,-y),(y,-x))[degrees//90]).T


def global_peak(delta):
    peak=float(np.nanmax(np.abs(delta)))
    return peak if peak>1e-12 else .001


def draw_palm(ax,values,options):
    if not math.isfinite(options.peak) or options.peak<=0:
        raise ValueError('Color limit must be positive and finite')
    points=rotate(POINTS,options.rotation); boundary=rotate(OUTLINE,options.rotation)
    if options.outline:
        ax.add_patch(Polygon(boundary,closed=True,facecolor='none',edgecolor='#333333',linewidth=.55))
    cmap=mpl.colormaps[options.cmap].with_extremes(bad='#d1d5db')
    collection=PatchCollection([Circle(tuple(p),28.5) for p in points],cmap=cmap,
                               norm=Normalize(-options.peak,options.peak),edgecolors='#777777',linewidths=.18)
    collection.set_array(np.ma.masked_invalid(values))
    ax.add_collection(collection)
    ax.set_xlim(boundary[:,0].min()-20,boundary[:,0].max()+20)
    ax.set_ylim(boundary[:,1].max()+20,boundary[:,1].min()-20)
    ax.set_aspect('equal'); ax.set_axis_off()
    return collection


def make_frame_figure(values,options,title='',demo=False):
    width=options.width_mm/25.4
    fig=Figure(figsize=(width,width*.91),dpi=150,facecolor='white')
    ax=fig.add_axes([.025,.065,.78 if options.colorbar else .95,.88])
    collection=draw_palm(ax,values,options)
    if title:
        ax.set_title(title,fontsize=7,pad=5)
    if options.colorbar:
        cax=fig.add_axes([.855,.22,.032,.56])
        bar=fig.colorbar(collection,cax=cax,extend='both' if np.any(np.abs(values)>options.peak) else 'neither')
        bar.solids.set_rasterized(False)
        bar.set_label('ΔV (V)',fontsize=7,labelpad=3)
        bar.ax.tick_params(labelsize=6,width=.5,length=2)
        bar.outline.set_linewidth(.5)
    if demo:
        fig.text(.5,.02,'SYNTHETIC DEMO — NOT EXPERIMENTAL DATA',ha='center',fontsize=5.5,color='#a33a28')
    return fig,collection


def make_contact_sheet(delta,indices,recording,options):
    columns=min(4,len(indices)); rows=math.ceil(len(indices)/columns)
    fig=Figure(figsize=(183/25.4,(rows*45+12)/25.4),dpi=150,facecolor='white')
    grid=fig.add_gridspec(rows,columns,left=.02,right=.88 if options.colorbar else .98,bottom=.07,top=.97,wspace=.08,hspace=.18)
    collection=None
    for k,index in enumerate(indices):
        ax=fig.add_subplot(grid[k//columns,k%columns])
        collection=draw_palm(ax,delta[index],options)
        if options.show_time:
            ax.set_title(f'{recording.times[index]:.3f} s',fontsize=7,pad=3)
    if options.colorbar:
        cax=fig.add_axes([.915,.22,.018,.55])
        bar=fig.colorbar(collection,cax=cax,extend='both' if np.any(np.abs(delta[indices])>options.peak) else 'neither')
        bar.solids.set_rasterized(False)
        bar.set_label('ΔV (V)',fontsize=7,labelpad=3)
        bar.ax.tick_params(labelsize=6,width=.5,length=2)
        bar.outline.set_linewidth(.5)
    if recording.demo:
        fig.text(.5,.015,'SYNTHETIC DEMO — NOT EXPERIMENTAL DATA',ha='center',fontsize=6,color='#a33a28')
    return fig


def export_frames(destination,recording,delta,indices,options,baseline,formats=('svg','pdf','png'),contact_sheet=True,reasons=None):
    indices=sorted(set(int(i) for i in indices))
    if not indices or any(i<0 or i>=len(delta) for i in indices):
        raise ValueError('Select a valid frame first.')
    if not 30<=options.width_mm<=300:
        raise ValueError('The single-frame width must be 30–300 mm.')
    if not formats or any(fmt not in ('svg','pdf','png') for fmt in formats):
        raise ValueError('Select SVG, PDF, or PNG.')
    root=Path(destination)
    root.mkdir(parents=True,exist_ok=True)
    name=datetime.now().strftime('palm_frames_%Y%m%d_%H%M%S_%f')
    folder=root/name; folder.mkdir()
    for index in indices:
        title=f'{recording.times[index]:.3f} s' if options.show_time else ''
        fig,_=make_frame_figure(delta[index],options,title,recording.demo)
        for fmt in formats:
            fig.savefig(folder/f'row{index+1:06d}_frame{recording.frame_ids[index]}.{fmt}',
                        format=fmt,dpi=600,transparent=options.transparent)
        fig.clear()
    if contact_sheet and len(indices)>1:
        fig=make_contact_sheet(delta,indices,recording,options)
        for fmt in formats:
            fig.savefig(folder/f'keyframes_contact_sheet.{fmt}',format=fmt,dpi=600,transparent=options.transparent)
        fig.clear()
    with (folder/'source_data.csv').open('w',encoding='utf-8-sig',newline='') as output:
        writer=csv.writer(output)
        writer.writerow(['row_1based','frame_id','time_s']+[f'Pad{i:02d}_delta_V' for i in range(1,65)])
        for index in indices:
            writer.writerow([index+1,int(recording.frame_ids[index]),f'{recording.times[index]:.9g}']+
                            ['' if not np.isfinite(v) else f'{v:.12g}' for v in delta[index]])
    recipe={'version':'1.0','source_sha256':recording.source_hash,'synthetic_demo':recording.demo,
            'channel_order':recording.channel_order,'recorded_value_kind':recording.kind,
            'baseline':baseline,'plot':asdict(options),'units':'delta_V (V)',
            'normalization':'none; one shared symmetric color limit',
            'missing_values':'gray; never replaced by zero','interpolation':'none',
            'geometry_units':'reference image pixels, not calibrated length',
            'layout_sha256':hashlib.sha256((ROOT/'palm_layout.json').read_bytes()).hexdigest(),
            'time_note':'recorded host time_s, or clearly flagged nominal estimate',
            'warnings':recording.warnings,'formats':list(formats),
            'frames':[{'row_1based':i+1,'frame_id':int(recording.frame_ids[i]),'time_s':float(recording.times[i]),
                       'selection_reason':(reasons or {}).get(i,'manual')} for i in indices]}
    (folder/'export_recipe.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return folder

