"""Independent device workers, timed motion plans and durable trial recording.

Device connections are explicit. UI drawing never owns either serial port.
Timestamps are host monotonic receipt/command times, not hardware synchronization.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import math
import queue
import re
import struct
import threading
import time
import uuid
import numpy as np

ROOT=Path(__file__).resolve().parent
OPEN=np.array([100.,0,0,0,0,0,0])
GRIP=np.array([100.,55,30,60,60,60,60])
TIGHT=np.array([100.,55,38,80,80,80,80])
PAD_WIRE=np.array([(7-i%8)*8+i//8 for i in range(64)])
KINDS=('prepare','baseline','place','move','hold','release','recover')


def now_ns():
    return time.perf_counter_ns()


def atomic_json(path,data):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def safe_id(value):
    value=str(value).strip()
    if not re.fullmatch(r'[\w-]{1,64}',value) or value in ('.','..'):
        raise ValueError('Session IDs may contain letters, digits, underscores, and hyphens, up to 64 characters.')
    return value


def grip_pose(percent):
    value=float(percent)
    if not math.isfinite(value) or not 0<=value<=100:
        raise ValueError('Closure must be 0–100%.')
    return OPEN+(GRIP-OPEN)*(value/75) if value<=75 else GRIP+(TIGHT-GRIP)*((value-75)/25)


@dataclass
class Stage:
    name: str
    kind: str
    target: float=0
    duration: float=1
    hold: float=0


def default_plan():
    return [Stage('Open / prepare','prepare',0,3),Stage('Unloaded baseline','baseline',0,1),
            Stage('Place object and move hand away','place',0,4),Stage('Grasp','move',75,3,2),
            Stage('Tighten','move',81.25,1,2),Stage('Relax','move',68.75,1,2),
            Stage('Release','release',0,3),Stage('Record recovery','recover',0,3)]


def default_robot_hand_no_fb_plan():
    return [Stage('Prepare: open palm','prepare',0,3),Stage('Unloaded baseline: keep still','baseline',0,1),
            Stage('Place object: keep palm open','place',0,4),Stage('Grasp and tighten','move',0,3,2),
            Stage('Release and remove object','release',0,3),Stage('Recovery: keep palm unloaded and still','recover',0,3)]


def validate_plan(stages):
    if not 4<=len(stages)<=32:
        raise ValueError('A motion plan must contain 4–32 stages.')
    for stage in stages:
        if stage.kind not in KINDS or not stage.name.strip() or len(stage.name)>60:
            raise ValueError('Invalid stage name or type.')
        if any(not math.isfinite(float(x)) for x in (stage.target,stage.duration,stage.hold)):
            raise ValueError('Motion parameters must be finite numbers.')
        if not .2<=stage.duration<=60 or not 0<=stage.hold<=60:
            raise ValueError('Movement/wait duration must be 0.2–60 s and additional hold must be 0–60 s.')
        grip_pose(stage.target)
        if stage.kind in ('prepare','release') and stage.target!=0:
            raise ValueError('The target for preparation and release stages must be 0%.')
    kinds=[s.kind for s in stages]
    if kinds[:3]!=['prepare','baseline','place'] or kinds.count('baseline')!=1:
        raise ValueError('The first stages must be preparation, baseline, and placement, in that order, with exactly one baseline stage.')
    if stages[1].duration<.5 or stages[2].duration<1:
        raise ValueError('The baseline must last at least 0.5 s and the placement interval at least 1 s.')
    if 'move' not in kinds or 'release' not in kinds or kinds[-1]!='recover':
        raise ValueError('The plan must include grasp motion and release, and end with recovery recording.')
    release=max(i for i,k in enumerate(kinds) if k=='release')
    if any(k in ('move','prepare') for k in kinds[release+1:]):
        raise ValueError('Only hold or recovery stages may follow the final release.')
    if sum(s.duration+s.hold for s in stages)>600:
        raise ValueError('The total trial duration must not exceed 600 s.')
    return stages


@dataclass
class SensorConfig:
    port: str=''
    baud: int=1_000_000
    full_scale: int=5
    invert: bool=False
    filter_frames: int=1
    simulate: bool=True

    def validate(self):
        if self.full_scale not in (5,10) or self.filter_frames not in (1,3,5,9):
            raise ValueError('Invalid input range or filter window.')
        if not 1200<=int(self.baud)<=4_000_000:
            raise ValueError('Invalid serial baud rate.')
        if not self.simulate and not self.port.strip():
            raise ValueError('Select a sensor serial port.')


class FrameParser:
    def __init__(self):
        self.buffer=bytearray(); self.bad=0

    def feed(self,data):
        self.buffer.extend(data); result=[]
        while len(self.buffer)>=2:
            p=self.buffer.find(b'\xa5\x5a')
            if p<0:
                self.buffer[:]=self.buffer[-1:] if self.buffer[-1:]==b'\xa5' else b''
                break
            if p:
                del self.buffer[:p]
            if len(self.buffer)<136:
                break
            if self.buffer[132:136]!=b'\x00\x00\x80\x7f':
                del self.buffer[0]; self.bad+=1; continue
            result.append((struct.unpack_from('<H',self.buffer,2)[0],struct.unpack_from('<64h',self.buffer,4)))
            del self.buffer[:136]
        return result


class TrialWriter(threading.Thread):
    """One writer owns all trial files. Raw samples flush at least every 40 frames."""
    def __init__(self,folder,metadata,finished,failed):
        super().__init__(daemon=True)
        self.folder=Path(folder); self.folder.mkdir(parents=True,exist_ok=False)
        self.meta=metadata; self.finished=finished; self.failed=failed
        self.q=queue.Queue(maxsize=10000); self.frames=[]; self.events=[]
        self.ending=False; self.error=None
        atomic_json(self.folder/'trial.json',self.meta)

    def put(self,kind,payload):
        if self.error:
            raise RuntimeError(self.error)
        try:
            self.q.put_nowait((kind,payload))
        except queue.Full as exc:
            raise RuntimeError('The disk-write queue is full. The trial was aborted to avoid silently dropping frames.') from exc

    def finish(self,status,reason):
        if self.ending:
            return
        self.ending=True
        # Called after the recorder is detached, so no producer can add frames.
        def enqueue():
            while self.is_alive():
                try:
                    self.q.put(('finish',(status,reason)),timeout=.1); return
                except queue.Full:
                    pass
        threading.Thread(target=enqueue,daemon=True).start()

    def csv_metadata(self,writer,delta=False):
        m=self.meta; cfg=m['sensor']
        for key,value in [('Layout','Palm64-v1'),('Synthetic',str(m['synthetic'])),('Trial ID',m['trial_id']),
                          ('Session ID',m['session_id']),('Unit','V'),('Input Range',f"±{cfg['full_scale']} V"),
                          ('Acquisition Mode',m.get('acquisition_mode','robot')),
                          ('Stage Semantics',m.get('stage_semantics','commanded phases')),
                          ('Signal Inverted',str(cfg['invert'])),('Filter',f"causal mean {cfg['filter_frames']} frames"),
                          ('Baseline Subtracted',str(delta)),('Channel Mapping','Physical PAD; legacy C1/R8=PAD01'),
                          ('Time Base','Host monotonic receipt time; not FPGA sample time')]:
            writer.writerow([key,value])
        if delta:
            writer.writerow(['Reference Voltages Pad01..Pad64']+m['reference_V'])

    def run(self):
        try:
            with (self.folder/'raw.csv').open('w',encoding='utf-8-sig',newline='') as raw, (self.folder/'events.jsonl').open('w',encoding='utf-8') as ev:
                writer=csv.writer(raw); self.csv_metadata(writer)
                writer.writerow(['time_s','frame_id','host_monotonic_ns','phase_index','phase_name','phase_kind','reference_ready']+
                                [name for i in range(1,65) for name in (f'Pad{i}_raw',f'Pad{i}_value')])
                raw.flush()
                while True:
                    kind,payload=self.q.get()
                    if kind=='finish':
                        status,reason=payload; break
                    if kind=='event':
                        self.events.append(payload); ev.write(json.dumps(payload,ensure_ascii=False)+'\n'); ev.flush()
                    else:
                        self.frames.append(payload)
                        t,fid,stamp,phase,codes,volts,ready=payload
                        writer.writerow([f'{t:.9f}',fid,stamp,phase['index'],phase['name'],phase['kind'],int(ready)]+
                                        [v for pair in zip(codes,volts) for v in pair])
                        if len(self.frames)%40==0:
                            raw.flush()
                raw.flush()
            self.finalize(status,reason)
        except Exception as exc:
            self.error=str(exc); self.meta.update(status='recording_error',reason=str(exc),review_status='flagged')
            try:
                atomic_json(self.folder/'trial.json',self.meta)
            except OSError:
                pass
            self.failed(str(exc))
        finally:
            self.finished(self.folder,self.meta)

    def finalize(self,status,reason):
        self.meta.update(status=status,reason=reason,review_status='pending',ended_utc=datetime.now(timezone.utc).isoformat(),
                         frame_count=len(self.frames),stage_events=self.events)
        baseline=[f[5] for f in self.frames if f[3]['kind']=='baseline']
        quality={'baseline_frame_count':len(baseline),'bad_packets':self.meta.get('bad_packets_during_trial',0),'issues':[]}
        if quality['bad_packets']:
            quality['issues'].append('Invalid serial packets detected')
        if self.frames:
            values=np.asarray([f[5] for f in self.frames]); codes=np.asarray([f[4] for f in self.frames])
            ids=np.array([f[1] for f in self.frames]); steps=(np.diff(ids)+65536)%65536
            drops=np.where((steps>1)&(steps<32768),steps-1,0)
            quality.update(frame_gaps=int(np.count_nonzero(steps!=1)),estimated_missing_frames=int(drops.sum()),
                           saturated_samples=int(np.count_nonzero((codes<=-32768)|(codes>=32767))),
                           duplicate_or_reset_events=int(np.count_nonzero((steps==0)|(steps>=32768))))
            if np.any(steps!=1):
                quality['issues'].append('Nonconsecutive frame IDs; check the timeline')
            if quality['saturated_samples']:
                quality['issues'].append('ADC full-scale samples detected')
            if len(baseline)>=5:
                reference=np.array(self.meta.get('reference_V',np.mean(baseline,axis=0))); delta=values-reference
                self.meta['reference_V']=reference.tolist()
                quality.update(baseline_rms_noise_V=float(np.sqrt(np.mean(np.var(baseline,axis=0)))),
                               peak_absolute_delta_V=float(np.max(np.abs(delta))))
                with (self.folder/'delta.csv').open('w',encoding='utf-8-sig',newline='') as file:
                    w=csv.writer(file); self.csv_metadata(w,True)
                    w.writerow(['time_s','frame_id','phase_index','phase_name','phase_kind']+[f'Pad{i:02d}_delta_V' for i in range(1,65)])
                    for frame,dv in zip(self.frames,delta):
                        t,fid,stamp,phase,*_=frame
                        w.writerow([f'{t:.9f}',fid,phase['index'],phase['name'],phase['kind'],*dv])
            else:
                quality['issues'].append('Fewer than 5 valid baseline frames; ΔV was not generated, but raw voltage was saved')
        else:
            quality['issues'].append('No valid sensor frames')
        if status not in ('command_completed','prompt_completed'):
            quality['issues'].append('Incomplete sequence: '+reason)
        self.meta['quality']=quality
        atomic_json(self.folder/'trial.json',self.meta)


class SensorWorker(threading.Thread):
    def __init__(self,engine,config):
        super().__init__(daemon=True); self.engine=engine; self.config=config
        self.stop_event=threading.Event(); self.parser=FrameParser(); self.port=None

    def run(self):
        try:
            if self.config.simulate:
                fid=0; start=time.perf_counter(); rng=np.random.default_rng(19)
                while not self.stop_event.is_set():
                    level=self.engine.commanded_percent/100
                    if self.engine.acquisition_mode=='robot_hand_no_fb':
                        phase=self.engine.phase_history[-1] if self.engine.phase_history else {}
                        level=.75 if self.engine.active and phase.get('kind') in ('move','hold') else 0
                    physical=rng.normal(0,8,64)+12000*level*np.exp(-((np.arange(64)-24)/12)**2)
                    physical+=4000*level*np.exp(-((np.arange(64)-49)/5)**2)
                    wire=np.zeros(64,dtype=np.int16); wire[PAD_WIRE]=np.clip(physical,-32768,32767).astype(np.int16)
                    self.engine.sensor_frame(fid,wire,now_ns(),0)
                    fid=(fid+1)&65535
                    self.stop_event.wait(max(0,start+fid*.025-time.perf_counter()) if fid else .025)
                    if fid==0:
                        start=time.perf_counter()
            else:
                import serial
                self.port=serial.Serial(self.config.port,self.config.baud,timeout=.05)
                while not self.stop_event.is_set():
                    data=self.port.read(min(max(self.port.in_waiting,1),8192))
                    stamp=now_ns()
                    for fid,wire in self.parser.feed(data):
                        self.engine.sensor_frame(fid,wire,stamp,self.parser.bad)
        except Exception as exc:
            if not self.stop_event.is_set():
                self.engine.device_error('sensor',str(exc))
        finally:
            if self.port is not None:
                self.port.close()
            self.engine.sensor_ready=False
            self.engine.notify('sensor_closed','Sensor disconnected')


class MotionCancelled(Exception):
    pass


class RobotHandNoFBPromptWorker(threading.Thread):
    """Sensor-only timed cues. Never calls, connects or commands the hand."""
    def __init__(self,engine,stages):
        super().__init__(daemon=True)
        self.engine=engine; self.stages=stages; self.cancel=threading.Event()

    def wait_stage(self,duration):
        scale=self.engine.simulation_time_scale if self.engine.sensor_config.simulate else 1
        deadline=time.perf_counter()+duration*scale
        while time.perf_counter()<deadline:
            if self.cancel.is_set() or not self.engine.active:
                raise MotionCancelled()
            if not self.engine.sensor_ready or now_ns()-self.engine.last_sensor_ns>750_000_000:
                self.engine.abort('No sensor data received for more than 0.75 s'); raise MotionCancelled()
            self.cancel.wait(min(.02,max(0,deadline-time.perf_counter())))
        if self.cancel.is_set() or not self.engine.active:
            raise MotionCancelled()

    def run(self):
        try:
            for index,stage in enumerate(self.stages):
                if self.cancel.is_set() or not self.engine.active:
                    raise MotionCancelled()
                self.engine.phase(index,stage.name,stage.kind,0)
                self.wait_stage(stage.duration)
                if stage.kind=='baseline':
                    self.engine.freeze_reference()
                if stage.hold:
                    self.engine.phase(index,stage.name+' / hold','hold',0)
                    self.wait_stage(stage.hold)
            self.engine.complete()
        except MotionCancelled:
            pass
        except Exception as exc:
            self.engine.device_error('prompt',str(exc))


class HandWorker(threading.Thread):
    def __init__(self,engine,port,simulate):
        super().__init__(daemon=True); self.engine=engine; self.port=port; self.simulate=simulate
        self.commands=queue.Queue(); self.cancel=threading.Event(); self.stop_event=threading.Event()
        self.hand=None; self.pose=OPEN.copy()

    def connect(self):
        if self.simulate:
            return
        try:
            from aero_open_sdk.aero_hand import AeroHand
        except ImportError as exc:
            raise RuntimeError(
                'Real hand control requires the external Aero Hand SDK '
                '(aero_open_sdk). The SDK is not included in this repository.'
            ) from exc
        from serial import SerialTimeoutException
        class CheckedHand(AeroHand):
            def _send_data(self,*args,**kwargs):
                try:
                    return super()._send_data(*args,**kwargs)
                except SerialTimeoutException as exc:
                    raise RuntimeError('Hand serial write timeout') from exc
        self.hand=CheckedHand(port=self.port,baudrate=921600)
        self.stop_event.wait(1)
        for channel in range(7):
            if self.stop_event.is_set():
                raise MotionCancelled()
            self.hand.set_torque(channel,400); self.hand.set_speed(channel,80)
        pose=self.hand.get_joint_positions_compact()
        if pose is None or len(pose)!=7 or not all(math.isfinite(x) for x in pose):
            raise RuntimeError('Cannot read the initial hand position; no motion command was sent')
        self.pose=np.clip(pose,0,[100,55,90,90,90,90,90]).astype(float)

    def submit(self,kind,payload):
        if self.engine.hand_busy:
            raise RuntimeError('The hand is moving. Stop it first.')
        self.cancel.clear(); self.engine.hand_busy=True
        self.commands.put((kind,payload))

    def run(self):
        try:
            self.connect()
            if self.stop_event.is_set():
                return
            self.engine.hand_ready=True; self.engine.notify('hand_ready','Hand connected; no motion command sent')
            while not self.stop_event.is_set():
                try:
                    kind,payload=self.commands.get(timeout=.05)
                except queue.Empty:
                    continue
                try:
                    if self.cancel.is_set():
                        raise MotionCancelled()
                    if kind=='plan':
                        self.run_plan(payload)
                    else:
                        target,duration=payload
                        self.move(target,duration,False)
                        self.engine.notify('manual_done','Manual motion command sequence completed')
                except MotionCancelled:
                    self.engine.notify('motion_stopped','Subsequent motion commands stopped')
                finally:
                    self.engine.hand_busy=False
        except MotionCancelled:
            pass
        except Exception as exc:
            self.engine.device_error('hand',str(exc))
        finally:
            self.engine.hand_ready=False; self.engine.hand_busy=False
            if self.hand is not None:
                self.hand.close()
            self.engine.notify('hand_closed','Hand serial port closed')

    def check(self,trial):
        if self.cancel.is_set() or self.stop_event.is_set():
            raise MotionCancelled()
        if trial and not self.engine.active:
            raise MotionCancelled()
        if trial and (not self.engine.sensor_ready or now_ns()-self.engine.last_sensor_ns>750_000_000):
            self.engine.abort('No sensor data received for more than 0.75 s')
            raise MotionCancelled()

    def move(self,target,duration,trial=True):
        scale=self.engine.simulation_time_scale if self.simulate else 1
        duration*=scale; start=self.pose.copy(); target=grip_pose(target)
        begun=time.perf_counter()
        while True:
            self.check(trial)
            ratio=min(1,(time.perf_counter()-begun)/duration); blend=ratio*ratio*(3-2*ratio)
            pose=start+(target-start)*blend
            if self.hand is not None:
                self.hand.set_joint_positions(pose.tolist())
            self.pose=pose
            self.engine.commanded_percent=float(np.mean(pose[3:])/80*100)
            if ratio>=1:
                break
            self.stop_event.wait(.02)

    def wait_stage(self,duration):
        until=time.perf_counter()+duration*(self.engine.simulation_time_scale if self.simulate else 1)
        while time.perf_counter()<until:
            self.check(True); self.stop_event.wait(min(.02,max(0,until-time.perf_counter())))

    def run_plan(self,stages):
        for index,stage in enumerate(stages):
            self.check(True); self.engine.phase(index,stage.name,stage.kind,stage.target)
            if stage.kind in ('prepare','move','release'):
                self.move(stage.target,stage.duration)
            else:
                self.wait_stage(stage.duration)
            if stage.kind=='baseline':
                self.engine.freeze_reference()
            if stage.hold>0:
                self.engine.phase(index,stage.name+' / hold','hold',stage.target)
                self.wait_stage(stage.hold)
        self.engine.complete()


class ExperimentEngine:
    def __init__(self,simulation_time_scale=1):
        self.events=queue.Queue(); self.lock=threading.RLock()
        self.sensor=None; self.hand=None; self.writer=None; self.writers=[]
        self.prompt_worker=None; self.acquisition_mode='robot'; self.active_plan=[]
        self.sensor_ready=False; self.hand_ready=False; self.hand_busy=False
        self.sensor_config=None; self.last_sensor_ns=0; self.latest=None; self.history=[]
        self.frame_count=0; self.bad_packets=0; self.phase_history=[]; self.reference=None; self.preview_reference=None; self.baseline_samples=[]
        self.commanded_percent=0.; self.simulation_time_scale=simulation_time_scale
        self.closing=False; self.start_ns=0

    @property
    def active(self):
        return self.writer is not None

    @property
    def prompt_busy(self):
        return self.prompt_worker is not None and self.prompt_worker.is_alive()

    def notify(self,kind,payload):
        self.events.put((kind,payload))

    def connect_sensor(self,config):
        config.validate()
        if self.sensor is not None and self.sensor.is_alive():
            raise RuntimeError('The sensor is already connected or connecting.')
        if self.hand is not None and self.hand.is_alive() and not config.simulate and not self.hand.simulate and self.hand.port==config.port:
            raise ValueError('The sensor and hand must use different serial ports.')
        self.sensor_config=config; self.history=[]; self.reference=None; self.preview_reference=None; self.latest=None; self.frame_count=0
        self.last_sensor_ns=0; self.sensor_ready=False
        self.sensor=SensorWorker(self,config); self.sensor.start()

    def connect_hand(self,port='',simulate=True):
        if self.active or self.prompt_busy:
            raise RuntimeError('The hand cannot be connected during acquisition.')
        if self.hand is not None and self.hand.is_alive():
            raise RuntimeError('The hand is already connected or connecting.')
        if not simulate and not port.strip():
            raise ValueError('Select a hand serial port.')
        if not simulate and self.simulation_time_scale!=1:
            raise ValueError('Accelerated tests cannot use a real robotic hand.')
        if self.sensor is not None and self.sensor.is_alive() and not simulate and not self.sensor_config.simulate and port==self.sensor_config.port:
            raise ValueError('The sensor and hand must use different serial ports.')
        self.hand=HandWorker(self,port,simulate); self.hand_ready=False; self.hand.start()

    def sensor_frame(self,fid,wire,stamp,bad):
        try:
            with self.lock:
                codes=np.array(wire,dtype=np.int16)[PAD_WIRE]
                config=self.sensor_config; self.history.append(codes.astype(float))
                self.history=self.history[-config.filter_frames:]
                volts=np.mean(self.history,axis=0)*config.full_scale/32768*(-1 if config.invert else 1)
                self.last_sensor_ns=stamp; self.frame_count+=1; self.bad_packets=bad
                first=not self.sensor_ready; self.sensor_ready=True
                phase=next((p for p in reversed(self.phase_history) if p['host_ns']<=stamp),
                           {'index':-1,'name':'Idle','kind':'idle'})
                if self.writer is not None and stamp>=self.start_ns:
                    if phase['kind']=='baseline':
                        self.baseline_samples.append(volts.copy())
                    self.writer.put('frame',((stamp-self.start_ns)/1e9,int(fid),int(stamp),phase.copy(),codes.tolist(),volts.tolist(),self.reference is not None))
                if self.preview_reference is None:
                    self.preview_reference=volts.copy()
                ref=self.reference if self.reference is not None else (np.mean(self.baseline_samples,axis=0) if self.baseline_samples else self.preview_reference)
                self.latest={'frame_id':int(fid),'voltage':volts,'delta':volts-ref,'phase':phase,
                             'reference_ready':self.reference is not None,'received_ns':stamp}
            if first:
                self.notify('sensor_ready','Valid 64-channel data frames received')
        except Exception as exc:
            self.device_error('recording',str(exc))

    def start_trial(self,root,session_id,stages,installation='palm-v1',mode='robot'):
        if mode not in ('robot','robot_hand_no_fb'):
            raise ValueError('Unknown acquisition mode.')
        stages=validate_plan([Stage(**asdict(s)) for s in stages])
        if mode=='robot_hand_no_fb':
            for stage in stages:
                stage.target=0
        with self.lock:
            if self.active or self.hand_busy or self.prompt_busy:
                raise RuntimeError('Motion or acquisition is still running. Wait until it finishes.')
            if not self.sensor_ready or now_ns()-self.last_sensor_ns>750_000_000:
                raise RuntimeError('Connect the sensor and confirm stable data reception first.')
            if mode=='robot':
                if not self.hand_ready:
                    raise RuntimeError('Connect the hand first.')
                if self.sensor_config.simulate!=self.hand.simulate:
                    raise RuntimeError('The sensor and hand must both use simulation or both use real hardware; mixed modes are not allowed.')
            self.acquisition_mode=mode; self.active_plan=stages
            session_id=safe_id(session_id)
            trial_id=datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
            folder=Path(root)/session_id/trial_id
            self.start_ns=now_ns(); self.reference=None; self.baseline_samples=[]; self.history=[]; self.phase_history=[]
            plan=[asdict(s) for s in stages]
            metadata={'schema':'palm-trial-v1','trial_id':trial_id,'session_id':session_id,'object_id':'',
                      'review_status':'pending','notes':'','status':'recording','created_utc':datetime.now(timezone.utc).isoformat(),
                      'host_start_ns':self.start_ns,'synthetic':self.sensor_config.simulate,'sensor':asdict(self.sensor_config),
                      'bad_packets_at_start':self.bad_packets,
                      'acquisition_mode':mode,
                      'hand':None if mode=='robot_hand_no_fb' else {'port':self.hand.port,'baud':921600,'speed':80,'torque_limit':400,'feedback':'initial_position_only'},
                      'plan':plan,'plan_sha256':hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),
                      'installation_version':installation,'simulation_time_scale':self.simulation_time_scale if self.sensor_config.simulate else 1,
                      'stage_semantics':('operator prompt times; not observed actions or contact detection' if mode=='robot_hand_no_fb' else 'commanded phases; not contact detection'),
                      'timing':'host receipt/prompt or command times; no hardware sync'}
            writer=TrialWriter(folder,metadata,self.trial_finished,lambda error:self.device_error('recording',error))
            self.writer=writer; self.writers.append(writer); writer.start()
            self.phase(-1,'Start recording','recording',0)
            try:
                if mode=='robot_hand_no_fb':
                    self.prompt_worker=RobotHandNoFBPromptWorker(self,stages); self.prompt_worker.start()
                else:
                    self.hand.submit('plan',stages)
            except Exception:
                self.abort('Motion submission failed'); raise
        self.notify('trial_started',str(folder)); return folder

    def phase(self,index,name,kind,target):
        with self.lock:
            stamp=now_ns(); phase={'index':index,'name':name,'kind':kind,'target_percent':target,
                                  'host_ns':stamp,'time_s':(stamp-self.start_ns)/1e9}
            self.phase_history.append(phase)
            if self.writer is not None:
                self.writer.put('event',phase)
        self.notify('phase',phase)

    def freeze_reference(self):
        with self.lock:
            if len(self.baseline_samples)<5:
                self.abort('Fewer than 5 valid baseline frames'); raise MotionCancelled()
            self.reference=np.mean(self.baseline_samples,axis=0)
            if self.writer is not None:
                self.writer.meta['reference_V']=self.reference.tolist()
                self.writer.meta['reference_sample_count']=len(self.baseline_samples)
        self.notify('reference','Unloaded baseline fixed')

    def complete(self):
        with self.lock:
            writer=self.writer; self.writer=None
            if writer is not None:
                writer.meta['bad_packets_during_trial']=max(0,self.bad_packets-writer.meta['bad_packets_at_start'])
        if writer is not None:
            robot_hand_no_fb=writer.meta.get('acquisition_mode')=='robot_hand_no_fb'
            writer.finish('prompt_completed' if robot_hand_no_fb else 'command_completed',
                          'Prompt sequence completed; actual actions require review' if robot_hand_no_fb else 'Command sequence completed; this does not confirm a secure grasp')
        self.notify('trial_finalizing','Acquisition complete; preparing ΔV and the quality summary')

    def abort(self,reason='Stopped by user'):
        if self.prompt_worker is not None:
            self.prompt_worker.cancel.set()
        if self.hand is not None and not (self.active and self.acquisition_mode=='robot_hand_no_fb'):
            self.hand.cancel.set()
        with self.lock:
            writer=self.writer; self.writer=None
            if writer is not None:
                writer.meta['bad_packets_during_trial']=max(0,self.bad_packets-writer.meta['bad_packets_at_start'])
                try:
                    writer.put('event',{'name':'Aborted','kind':'abort','index':-1,'host_ns':now_ns(),
                                        'time_s':(now_ns()-self.start_ns)/1e9,'reason':reason})
                except RuntimeError:
                    pass
        if writer is not None:
            writer.finish('aborted',reason)
        self.notify('aborted',reason)

    def trial_finished(self,folder,metadata):
        self.notify('trial_finished',{'folder':str(folder),'metadata':metadata})

    def device_error(self,device,message):
        if device=='sensor':
            self.sensor_ready=False
        if device=='hand':
            self.hand_ready=False
        self.abort(f'{device}: {message}'); self.notify('error',f'{device}: {message}')

    def manual(self,target,duration=3):
        if self.active or self.prompt_busy:
            raise RuntimeError('Manual motion cannot be inserted during acquisition. Stop the current trial first.')
        if not self.hand_ready:
            raise RuntimeError('Connect the hand first.')
        grip_pose(target); self.hand.submit('manual',(target,float(duration)))

    def capture_reference(self):
        with self.lock:
            if self.active:
                raise RuntimeError('The trial baseline is fixed by the plan and cannot be changed manually.')
            if not self.sensor_ready or self.latest is None:
                raise RuntimeError('No valid sensor data yet.')
            self.reference=self.latest['voltage'].copy()
        self.notify('reference','Preview reference set; each trial will acquire a new unloaded baseline')

    def disconnect(self,device):
        self.abort('Disconnect device')
        worker=self.sensor if device=='sensor' else self.hand
        if worker:
            worker.stop_event.set()
        if device=='sensor':
            self.sensor_ready=False
        else:
            self.hand_ready=False

    def shutdown(self):
        self.closing=True; self.abort('Close application')
        if self.prompt_worker is not None and self.prompt_worker.is_alive():
            self.prompt_worker.join(timeout=3)
        for worker in (self.sensor,self.hand):
            if worker:
                worker.stop_event.set()
        for worker in (self.sensor,self.hand):
            if worker and worker.is_alive():
                worker.join(timeout=3)
        for writer in self.writers:
            if writer.is_alive():
                writer.join()

    def trash_trial(self,root,folder):
        """Move a completed trial to a local, recoverable recycle bin."""
        root=Path(root).resolve(); folder=Path(folder).resolve()
        if folder.parent.parent!=root or folder.parent.name=='.trash' or folder.is_symlink():
            raise ValueError('Only trials inside the current data folder can be deleted.')
        with self.lock:
            if any(w.is_alive() and w.folder.resolve()==folder for w in self.writers):
                raise RuntimeError('This trial is still recording or writing data. Wait until it finishes before deleting it.')
            meta=json.loads((folder/'trial.json').read_text(encoding='utf-8'))
            if meta.get('status')=='recording':
                raise RuntimeError('This trial is still marked as recording and cannot be deleted.')
            destination=root/'.trash'/(folder.name+'_'+uuid.uuid4().hex[:8])
            destination.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(folder/'trash_origin.json',{'session_id':folder.parent.name,'trial_id':folder.name,
                        'deleted_utc':datetime.now(timezone.utc).isoformat()})
            folder.rename(destination)
        return destination

    def restore_trial(self,root,folder):
        root=Path(root).resolve(); folder=Path(folder).resolve()
        if folder.parent!=root/'.trash':
            raise ValueError('Only trials in the current data-folder trash can be restored.')
        meta=json.loads((folder/'trash_origin.json').read_text(encoding='utf-8'))
        destination=root/safe_id(meta['session_id'])/safe_id(meta['trial_id'])
        if destination.exists():
            raise ValueError('A trial with the same name already exists at the original location; it was not overwritten.')
        destination.parent.mkdir(parents=True,exist_ok=True)
        folder.rename(destination); (destination/'trash_origin.json').unlink()
        return destination


def save_review(folder,object_id,quality,notes):
    folder=Path(folder); path=folder/'trial.json'; data=json.loads(path.read_text(encoding='utf-8'))
    if data['status']=='recording':
        raise ValueError('Acquisition is incomplete; annotation is not yet available.')
    if quality not in ('pending','accepted','flagged','excluded'):
        raise ValueError('Invalid quality label.')
    if quality=='accepted' and object_id not in ('baseball','tennis_ball','soft_sponge_ball','silicone_ball'):
        raise ValueError('Select the object class before marking the trial as accepted.')
    event={'utc':datetime.now(timezone.utc).isoformat(),'object_id':object_id,'review_status':quality,'notes':notes}
    data.update(event); atomic_json(path,data)
    with (folder/'review_history.jsonl').open('a',encoding='utf-8') as file:
        file.write(json.dumps(event,ensure_ascii=False)+'\n')
    return data
