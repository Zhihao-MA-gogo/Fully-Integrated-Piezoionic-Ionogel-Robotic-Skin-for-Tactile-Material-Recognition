#!/usr/bin/env python3
"""Integrated palm experiment workbench. Default device mode is simulation."""
import os
from pathlib import Path
import json
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from dataclasses import asdict

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplconfig'))
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from palm_data_viewer import PalmDataViewer
from palm_data import load_csv, recommend_frames
from palm_plot import make_frame_figure, make_contact_sheet, PlotOptions, global_peak
from experiment_core import ExperimentEngine, SensorConfig, Stage, default_plan, default_robot_hand_no_fb_plan, validate_plan, atomic_json, now_ns, save_review

KIND_LABELS={'prepare':'Open / prepare','baseline':'Unloaded baseline','place':'Wait for object placement','move':'Grasp / adjust','hold':'Hold','release':'Release','recover':'Record recovery'}
BALLS={'Unlabeled':'','Baseball':'baseball','Tennis ball':'tennis_ball','Soft sponge ball':'soft_sponge_ball','Silicone ball':'silicone_ball'}
QUALITY={'Pending review':'pending','Accepted':'accepted','Needs review':'flagged','Excluded (raw data retained)':'excluded'}
ROBOT_HAND_NO_FB_CUES={'prepare':'Open the palm and prepare to start.','baseline':'Keep the palm unloaded and still; do not touch the object or press the sensors.',
            'place':'Place the object in the palm without tightening the grasp yet.','move':'Follow the stage prompt to grasp, tighten, or relax.',
            'hold':'Maintain the current grasp.','release':'Open the palm and remove the object.','recover':'Keep the palm unloaded and still while the signal recovers.'}


def saved_acquisition_mode(data):
    mode=data.get('acquisition_mode','robot')
    return 'robot_hand_no_fb' if mode=='human' else mode


class AcquisitionTab(ttk.Frame):
    def __init__(self,parent,app,robot_hand_no_fb=False):
        super().__init__(parent,padding=10); self.app=app; self.engine=app.engine
        self.robot_hand_no_fb=robot_hand_no_fb; self.mode='robot_hand_no_fb' if robot_hand_no_fb else 'robot'
        self.plan=default_robot_hand_no_fb_plan() if robot_hand_no_fb else default_plan(); self.selected=0; self.release_pending=False
        self.simulate=tk.BooleanVar(value=True); self.sensor_port=tk.StringVar(); self.hand_port=tk.StringVar()
        self.full_scale=tk.StringVar(value='5'); self.filter_frames=tk.StringVar(value='1'); self.invert=tk.BooleanVar(value=False)
        self.sensor_status=tk.StringVar(value='Sensor disconnected'); self.hand_status=tk.StringVar(value='Hand disconnected')
        self.phase_text=tk.StringVar(value='Ready: connect simulated devices, or disable simulation and select hardware ports.')
        self.sample_text=tk.StringVar(value='No data yet'); self.live_peak=tk.StringVar(value='1')
        self.session=tk.StringVar(value=time.strftime('session_%Y%m%d_01'))
        self.installation=tk.StringVar(value='palm-v1'); self.output=tk.StringVar(value=str(ROOT/'trials'))
        self.stage_name=tk.StringVar(); self.stage_kind=tk.StringVar(); self.target=tk.DoubleVar(value=0)
        self.duration=tk.DoubleVar(value=1); self.hold=tk.DoubleVar(value=0); self.total=tk.StringVar()
        self.sound=tk.BooleanVar(value=True)
        if robot_hand_no_fb:
            # Both tabs share one connection owner and one recording directory.
            for name in ('simulate','sensor_port','hand_port','full_scale','filter_frames','invert',
                         'sensor_status','hand_status','session','installation','output'):
                setattr(self,name,getattr(app.acquisition,name))
            self.phase_text.set('Acquisition (no feedback): connect the sensor and follow the stage prompts.')
        self._build(); self.refresh_plan(); self.refresh_ports()
        self.last_draw=0; self.last_frame=-1

    def call(self,fn):
        try:
            fn()
        except Exception as exc:
            self.phase_text.set(str(exc)); messagebox.showerror('Operation incomplete',str(exc),parent=self)

    def _build(self):
        devices=ttk.LabelFrame(self,text='Sensor connection (shared with the robot acquisition tab)' if self.robot_hand_no_fb else 'Device connections',padding=8); devices.pack(fill='x')
        top=ttk.Frame(devices); top.pack(fill='x')
        self.sim_check=ttk.Checkbutton(top,text='Simulate devices (no hardware ports)',variable=self.simulate)
        self.sim_check.pack(side='left'); ttk.Button(top,text='Refresh ports',command=self.refresh_ports).pack(side='left',padx=8)
        ttk.Label(top,text='This tab records tactile signals and shows prompts; it sends no hand motion commands.' if self.robot_hand_no_fb else 'Connecting reads the initial position. Motion starts only when acquisition begins.').pack(side='left',padx=8)
        row=ttk.Frame(devices); row.pack(fill='x',pady=4)
        ttk.Label(row,text='Tactile sensor · 1,000,000 baud').pack(side='left')
        self.sensor_combo=ttk.Combobox(row,textvariable=self.sensor_port,width=37); self.sensor_combo.pack(side='left',padx=5)
        self.sensor_connect=ttk.Button(row,text='Connect sensor',command=lambda:self.call(self.connect_sensor)); self.sensor_connect.pack(side='left')
        ttk.Button(row,text='Disconnect',command=lambda:self.engine.disconnect('sensor')).pack(side='left',padx=3)
        ttk.Label(row,text='Range ±').pack(side='left',padx=(7,0))
        self.range_combo=ttk.Combobox(row,textvariable=self.full_scale,values=('5','10'),width=3,state='readonly'); self.range_combo.pack(side='left')
        ttk.Label(row,text='V  Mean window').pack(side='left')
        self.filter_combo=ttk.Combobox(row,textvariable=self.filter_frames,values=('1','3','5','9'),width=3,state='readonly'); self.filter_combo.pack(side='left')
        self.invert_check=ttk.Checkbutton(row,text='Invert',variable=self.invert); self.invert_check.pack(side='left',padx=5)
        ttk.Label(row,textvariable=self.sensor_status).pack(side='left',padx=7)
        row=ttk.Frame(devices); row.pack(fill='x')
        ttk.Label(row,text='Aero Hand · 921,600 baud').pack(side='left')
        self.hand_combo=ttk.Combobox(row,textvariable=self.hand_port,width=37); self.hand_combo.pack(side='left',padx=5)
        self.hand_connect=ttk.Button(row,text='Connect hand',command=lambda:self.call(self.connect_hand)); self.hand_connect.pack(side='left')
        ttk.Button(row,text='Disconnect',command=lambda:self.engine.disconnect('hand')).pack(side='left',padx=3)
        ttk.Label(row,textvariable=self.hand_status).pack(side='left',padx=10)
        if self.robot_hand_no_fb:
            row.pack_forget()

        area=ttk.Frame(self); area.pack(fill='both',expand=True,pady=8)
        area.columnconfigure(0,weight=1); area.columnconfigure(1,weight=1); area.rowconfigure(0,weight=1)
        editor=ttk.LabelFrame(area,text='Motion plan',padding=8); editor.grid(row=0,column=0,sticky='nsew',padx=(0,8))
        columns=('name','kind','target','duration','hold')
        self.tree=ttk.Treeview(editor,columns=columns,show='headings',height=9,selectmode='browse')
        for key,label,width in [('name','Stage',120),('kind','Type',140),('target','Closure / %',85),('duration','Move/wait / s',105),('hold','Hold / s',65)]:
            self.tree.heading(key,text=label); self.tree.column(key,width=width,stretch=key=='name')
        self.tree.pack(fill='both',expand=True); self.tree.bind('<<TreeviewSelect>>',self.choose_stage)
        if self.robot_hand_no_fb:
            self.tree.configure(displaycolumns=('name','kind','duration','hold'))
            self.tree.heading('duration',text='Duration / s')
        row=ttk.Frame(editor); row.pack(fill='x',pady=5)
        for text,func in [('Up',lambda:self.reorder(-1)),('Down',lambda:self.reorder(1)),('Duplicate',self.duplicate),('Delete',self.delete),('Default plan',self.reset_plan)]:
            ttk.Button(row,text=text,command=lambda f=func:self.call(f)).pack(side='left',padx=2)
        row=ttk.Frame(editor); row.pack(fill='x',pady=4)
        ttk.Entry(row,textvariable=self.stage_name,width=23).pack(side='left')
        ttk.Combobox(row,textvariable=self.stage_kind,values=tuple(KIND_LABELS.values()),width=15,state='readonly').pack(side='left',padx=5)
        sliders=[('Target closure / %',self.target,0,100),('Move or wait / s',self.duration,.2,10),('Additional hold / s',self.hold,0,10)]
        if self.robot_hand_no_fb:
            sliders=[('Perform or wait / s',self.duration,.2,30),('Additional hold / s',self.hold,0,30)]
        for label,var,low,high in sliders:
            row=ttk.Frame(editor); row.pack(fill='x',pady=3)
            ttk.Label(row,text=label,width=20).pack(side='left')
            ttk.Scale(row,from_=low,to=high,variable=var).pack(side='left',fill='x',expand=True,padx=5)
            ttk.Entry(row,textvariable=var,width=8).pack(side='left')
        row=ttk.Frame(editor); row.pack(fill='x',pady=6)
        ttk.Button(row,text='Apply to selected stage',command=lambda:self.call(self.apply_stage)).pack(side='left')
        ttk.Button(row,text='Save plan',command=lambda:self.call(self.save_plan)).pack(side='left',padx=4)
        ttk.Button(row,text='Load plan',command=lambda:self.call(self.load_plan)).pack(side='left')
        ttk.Label(editor,textvariable=self.total).pack(anchor='w',pady=4)
        note=('Stage names are operator prompts, such as grasp, tighten, or relax.\nStage timestamps mark prompts; review the traces to identify actual contact.' if self.robot_hand_no_fb else
              '0% = open; 75% = tested baseline grasp; 100% = maximum configured closure.\nThe slider controls position, not contact force. First stages: prepare → baseline → placement.')
        ttk.Label(editor,text=note,wraplength=550).pack(anchor='w')
        if self.robot_hand_no_fb:
            ttk.Checkbutton(editor,text='Beep on stage changes',variable=self.sound).pack(anchor='w',pady=5)

        live=ttk.LabelFrame(area,text='Live palm ΔV',padding=8); live.grid(row=0,column=1,sticky='nsew')
        self.fig,self.artist=make_frame_figure(np.zeros(64),PlotOptions(peak=1))
        self.live_canvas=FigureCanvasTkAgg(self.fig,master=live); self.live_canvas.get_tk_widget().pack(fill='both',expand=True)
        ttk.Label(live,textvariable=self.sample_text,wraplength=550).pack(fill='x')
        row=ttk.Frame(live); row.pack(fill='x',pady=4)
        ttk.Label(row,text='Display range ±').pack(side='left'); ttk.Entry(row,textvariable=self.live_peak,width=8).pack(side='left')
        ttk.Label(row,text='V (colors only)').pack(side='left')
        ttk.Button(row,text='Set unloaded reference',command=lambda:self.call(self.engine.capture_reference)).pack(side='left',padx=6)
        row=ttk.Frame(live); row.pack(fill='x',pady=5)
        self.manual_buttons=[]
        actions=[('Grasp',lambda:self.engine.manual(75,3)),('Release',self.release),
                            ('Relax',lambda:self.engine.manual(max(0,self.engine.commanded_percent-6.25),.8)),
                            ('Tighten',lambda:self.engine.manual(min(100,self.engine.commanded_percent+6.25),.8))]
        for text,action in ([] if self.robot_hand_no_fb else actions):
            button=ttk.Button(row,text=text,command=lambda f=action:self.call(f)); button.pack(side='left',expand=True,fill='x',padx=2)
            self.manual_buttons.append((text,button))
        ttk.Label(live,text='Follow the prompts and countdown. After stopping, release and remove the object.' if self.robot_hand_no_fb else 'Stop cancels subsequent commands. Release aborts the trial and opens the hand.',wraplength=550).pack(anchor='w')

        trial=ttk.LabelFrame(self,text='Trial recording',padding=8); trial.pack(fill='x')
        row=ttk.Frame(trial); row.pack(fill='x')
        ttk.Label(row,text='Session').pack(side='left'); ttk.Entry(row,textvariable=self.session,width=23).pack(side='left',padx=5)
        ttk.Label(row,text='Installation').pack(side='left'); ttk.Entry(row,textvariable=self.installation,width=14).pack(side='left',padx=5)
        ttk.Label(row,text='Data folder').pack(side='left'); ttk.Entry(row,textvariable=self.output).pack(side='left',expand=True,fill='x',padx=5)
        ttk.Button(row,text='Browse',command=self.choose_output).pack(side='left')
        row=ttk.Frame(trial); row.pack(fill='x',pady=(7,0))
        self.start_button=ttk.Button(row,text='Start acquisition',command=lambda:self.call(self.start_trial)); self.start_button.pack(side='left')
        ttk.Button(row,text='Stop / keep data',command=lambda:self.engine.abort('Stopped by user')).pack(side='left',padx=8)
        self.progress=ttk.Progressbar(row,mode='determinate'); self.progress.pack(side='left',fill='x',expand=True,padx=8)
        ttk.Label(trial,textvariable=self.phase_text,font=('TkDefaultFont',15 if self.robot_hand_no_fb else 11,'bold'),wraplength=1250).pack(fill='x',pady=(6,0))

    def refresh_ports(self):
        try:
            from serial.tools import list_ports
            ports=list(list_ports.comports()); choices=[p.device+' | '+(p.description or '') for p in ports]
            self.sensor_combo['values']=choices; self.hand_combo['values']=choices
            hands=[p for p in ports if p.vid==0x303A and p.pid==0x1001]
            if len(hands)==1 and not self.engine.hand_ready:
                self.hand_port.set(hands[0].device)
            others=[p for p in ports if p.device!=self.hand_port.get().split(' | ')[0]]
            if len(others)==1 and not self.engine.sensor_ready:
                self.sensor_port.set(others[0].device)
        except ImportError:
            self.phase_text.set('pyserial is missing; install it in your Python environment.')

    def connect_sensor(self):
        config=SensorConfig(self.sensor_port.get().split(' | ')[0],1_000_000,int(self.full_scale.get()),
                            self.invert.get(),int(self.filter_frames.get()),self.simulate.get())
        self.engine.connect_sensor(config); self.sensor_status.set('Waiting for valid frames...')

    def connect_hand(self):
        self.engine.connect_hand(self.hand_port.get().split(' | ')[0],self.simulate.get()); self.hand_status.set('Connecting...')

    def editable(self):
        if self.engine.active or self.engine.hand_busy or self.engine.prompt_busy or self.release_pending:
            raise RuntimeError('The plan is locked during motion. Stop before editing.')

    def refresh_plan(self):
        self.tree.delete(*self.tree.get_children())
        for i,s in enumerate(self.plan):
            self.tree.insert('','end',iid=str(i),values=(s.name,KIND_LABELS[s.kind],f'{s.target:.2f}',f'{s.duration:.2f}',f'{s.hold:.2f}'))
        self.selected=min(self.selected,len(self.plan)-1)
        if self.plan:
            self.tree.selection_set(str(self.selected)); self.choose_stage()
        self.total.set(f'Total: {sum(s.duration+s.hold for s in self.plan):.2f} s · {len(self.plan)} stages · Plan saved with each trial')

    def choose_stage(self,event=None):
        selected=self.tree.selection()
        if selected:
            self.selected=int(selected[0]); s=self.plan[self.selected]
            self.stage_name.set(s.name); self.stage_kind.set(KIND_LABELS[s.kind])
            self.target.set(s.target); self.duration.set(s.duration); self.hold.set(s.hold)

    def apply_stage(self):
        self.editable(); kind=next(k for k,v in KIND_LABELS.items() if v==self.stage_kind.get())
        stage=Stage(self.stage_name.get(),kind,0 if self.robot_hand_no_fb else round(self.target.get(),3),round(self.duration.get(),3),round(self.hold.get(),3))
        if kind in ('prepare','release'):
            stage.target=0
        candidate=self.plan.copy(); candidate[self.selected]=stage; validate_plan(candidate)
        self.plan=candidate; self.refresh_plan()

    def reorder(self,offset):
        self.editable(); index=self.selected+offset
        if 0<=index<len(self.plan):
            candidate=self.plan.copy(); candidate[index],candidate[self.selected]=candidate[self.selected],candidate[index]
            validate_plan(candidate); self.plan=candidate; self.selected=index; self.refresh_plan()

    def duplicate(self):
        self.editable(); candidate=self.plan.copy(); candidate.insert(self.selected+1,Stage(**asdict(candidate[self.selected])))
        validate_plan(candidate); self.plan=candidate; self.selected+=1; self.refresh_plan()

    def delete(self):
        self.editable(); candidate=self.plan.copy(); candidate.pop(self.selected); validate_plan(candidate)
        self.plan=candidate; self.refresh_plan()

    def reset_plan(self):
        self.editable(); self.plan=default_robot_hand_no_fb_plan() if self.robot_hand_no_fb else default_plan(); self.selected=0; self.refresh_plan()

    def save_plan(self):
        path=filedialog.asksaveasfilename(parent=self,title='Save motion plan',defaultextension='.json',filetypes=[('JSON','*.json')])
        if path:
            atomic_json(path,{'schema':'palm-motion-v1','acquisition_mode':self.mode,'stages':[asdict(s) for s in validate_plan(self.plan)]})

    def load_plan(self):
        self.editable(); path=filedialog.askopenfilename(parent=self,title='Load motion plan',filetypes=[('JSON','*.json')])
        if path:
            data=json.loads(Path(path).read_text(encoding='utf-8'))
            if saved_acquisition_mode(data)!=self.mode:
                raise ValueError('Plan mode mismatch. Load it in the robot acquisition or Acquisition (no feedback) tab as appropriate.')
            plan=validate_plan([Stage(**s) for s in data['stages']]); self.plan=plan; self.selected=0; self.refresh_plan()

    def choose_output(self):
        directory=filedialog.askdirectory(parent=self,title='Select the experiment data folder')
        if directory:
            self.output.set(directory); self.app.review.refresh()

    def start_trial(self):
        self.editable(); validate_plan(self.plan)
        folder=self.engine.start_trial(self.output.get(),self.session.get(),self.plan,self.installation.get(),mode=self.mode)
        self.phase_text.set('Recording started. Follow the stage prompts.' if self.robot_hand_no_fb else 'Recording started. Opening the hand for preparation.'); return folder

    def release(self):
        if self.engine.active and self.engine.acquisition_mode=='robot_hand_no_fb':
            raise RuntimeError('Acquisition (no feedback) is running. Stop recording in that tab and release the object yourself.')
        if not self.engine.hand_ready:
            raise RuntimeError('The hand is disconnected; a release command cannot be sent.')
        if self.release_pending:
            return
        self.engine.abort('Release requested by user'); self.release_pending=True; begun=time.monotonic()
        def send_when_idle():
            if not self.engine.hand_ready or self.engine.closing:
                self.release_pending=False; return
            if not self.engine.hand_busy:
                self.release_pending=False; self.call(lambda:self.engine.manual(0,3)); return
            if time.monotonic()-begun>2:
                self.release_pending=False; self.phase_text.set('The motion worker did not stop in time. No new release command was sent.'); return
            self.after(25,send_when_idle)
        send_when_idle()

    def poll(self):
        sensor_live=self.engine.sensor is not None and self.engine.sensor.is_alive()
        hand_live=self.engine.hand is not None and self.engine.hand.is_alive()
        for widget in (self.sim_check,):
            widget.configure(state='disabled' if sensor_live or hand_live else 'normal')
        for widget in (self.sensor_combo,self.range_combo,self.filter_combo,self.invert_check,self.sensor_connect):
            widget.configure(state='disabled' if sensor_live else ('readonly' if widget in (self.range_combo,self.filter_combo) else 'normal'))
        for widget in (self.hand_combo,self.hand_connect):
            widget.configure(state='disabled' if hand_live or self.engine.active else 'normal')
        idle=not self.engine.active and not self.engine.hand_busy and not self.engine.prompt_busy and not self.release_pending
        fresh=now_ns()-self.engine.last_sensor_ns<750_000_000
        self.start_button.configure(state='normal' if idle and self.engine.sensor_ready and fresh and (self.robot_hand_no_fb or self.engine.hand_ready) else 'disabled')
        for text,button in self.manual_buttons:
            blocked=self.engine.active and self.engine.acquisition_mode=='robot_hand_no_fb'
            button.configure(state='normal' if self.engine.hand_ready and not blocked and (idle or text=='Release') else 'disabled')
        latest=self.engine.latest
        if latest is not None and time.monotonic()-self.last_draw>.12:
            self.last_draw=time.monotonic()
            peak=1.
            try:
                candidate=float(self.live_peak.get())
                if np.isfinite(candidate) and candidate>0:
                    peak=candidate
            except ValueError:
                pass
            self.artist.set_clim(-peak,peak); self.artist.set_array(latest['delta']); self.live_canvas.draw_idle()
            mode='Simulation' if self.engine.sensor_config.simulate else 'Hardware'
            ref='Baseline fixed' if latest['reference_ready'] else 'Waiting for trial baseline (provisional display)'
            self.sample_text.set(f'{mode} · Frame {latest["frame_id"]} · Received {self.engine.frame_count} frames · Invalid packets {self.engine.bad_packets}\n{ref}')
            if not fresh and self.engine.sensor_ready:
                self.sensor_status.set('No recent data')
        if self.engine.active:
            if self.engine.acquisition_mode!=self.mode:
                self.phase_text.set('The other acquisition tab is recording. Wait until it finishes.'); return
            plan=self.engine.active_plan
            scale=self.engine.simulation_time_scale if self.engine.sensor_config.simulate else 1
            total=sum(s.duration+s.hold for s in plan)*scale
            self.progress['value']=min(100,(now_ns()-self.engine.start_ns)/1e9/max(total,.001)*100)
            if self.engine.phase_history:
                phase=self.engine.phase_history[-1]; index=phase['index']
                if 0<=index<len(plan):
                    stage=plan[index]
                    duration=stage.hold if phase['kind']=='hold' and stage.kind!='hold' else stage.duration
                    left=max(0,duration*scale-(now_ns()-phase['host_ns'])/1e9)
                    cue=ROBOT_HAND_NO_FB_CUES.get(phase['kind'],'') if self.robot_hand_no_fb else ('Place the object and move your hand away.' if phase['kind']=='place' else '')
                    self.phase_text.set(f"Stage {index+1}/{len(plan)}: {phase['name']} · {left:.1f} s remaining.\n{cue}")


class ReviewTab(ttk.Frame):
    def __init__(self,parent,app):
        super().__init__(parent,padding=10); self.app=app; self.current_folder=None; self.trials={}; self.recording=None
        self.ball=tk.StringVar(value='Unlabeled'); self.quality=tk.StringVar(value='Pending review'); self.notes=tk.StringVar(); self.info=tk.StringVar(value='Completed trials will appear here automatically.')
        toolbar=ttk.Frame(self); toolbar.pack(fill='x')
        ttk.Button(toolbar,text='Refresh trials',command=self.refresh).pack(side='left')
        ttk.Button(toolbar,text='Open in figure viewer',command=self.to_paper).pack(side='left',padx=8)
        ttk.Button(toolbar,text='Delete selected trial',command=self.delete_trial).pack(side='left',padx=4)
        ttk.Button(toolbar,text='Trash / restore',command=self.open_trash).pack(side='left',padx=4)
        ttk.Label(toolbar,text='Delete moves data to trash; Excluded is a quality label only.').pack(side='left',padx=8)
        body=ttk.Frame(self); body.pack(fill='both',expand=True,pady=8)
        body.columnconfigure(1,weight=1); body.rowconfigure(0,weight=1)
        self.tree=ttk.Treeview(body,columns=('trial','object','quality'),show='headings',selectmode='browse')
        for key,text,width in [('trial','Trial',220),('object','Object',105),('quality','Quality',80)]:
            self.tree.heading(key,text=text); self.tree.column(key,width=width)
        self.tree.grid(row=0,column=0,sticky='nsew',padx=(0,10)); self.tree.bind('<<TreeviewSelect>>',self.selected)
        self.preview=ttk.Frame(body); self.preview.grid(row=0,column=1,sticky='nsew')
        ttk.Label(self.preview,text='Select a trial to view key frames',anchor='center').pack(fill='both',expand=True)
        ttk.Label(self,textvariable=self.info,wraplength=1240).pack(fill='x',pady=7)
        labels=ttk.LabelFrame(self,text='Dataset annotation',padding=10); labels.pack(fill='x')
        ttk.Label(labels,text='Object class').pack(side='left'); ttk.Combobox(labels,textvariable=self.ball,values=tuple(BALLS),state='readonly',width=20).pack(side='left',padx=6)
        ttk.Label(labels,text='Quality').pack(side='left'); ttk.Combobox(labels,textvariable=self.quality,values=tuple(QUALITY),state='readonly',width=22).pack(side='left',padx=6)
        ttk.Label(labels,text='Notes').pack(side='left'); ttk.Entry(labels,textvariable=self.notes).pack(side='left',fill='x',expand=True,padx=6)
        ttk.Button(labels,text='Save labels and quality',command=self.save).pack(side='left')

    def refresh(self,select=None):
        root=Path(self.app.acquisition.output.get()); self.tree.delete(*self.tree.get_children()); self.trials={}
        if root.exists():
            for path in sorted(root.glob('*/*/trial.json'),reverse=True):
                if path.parent.parent.name=='.trash':
                    continue
                try:
                    data=json.loads(path.read_text(encoding='utf-8')); key=str(path.parent)
                    self.trials[key]=data
                    prefix=('[Simulated] ' if data.get('synthetic') else '')+('[No feedback] ' if saved_acquisition_mode(data)=='robot_hand_no_fb' else '[Robot] ')
                    self.tree.insert('','end',iid=key,values=(prefix+data['trial_id'],data.get('object_id') or 'Unlabeled',data.get('review_status','pending')))
                except (OSError,ValueError,KeyError):
                    continue
        choice=str(select or self.current_folder or '')
        if choice in self.trials:
            self.tree.selection_set(choice); self.tree.see(choice)

    def selected(self,event=None):
        selection=self.tree.selection()
        if not selection:
            return
        self.load_trial(Path(selection[0]))

    def load_trial(self,folder):
        try:
            self.current_folder=Path(folder); data=json.loads((self.current_folder/'trial.json').read_text(encoding='utf-8'))
            self.ball.set(next((k for k,v in BALLS.items() if v==data.get('object_id')),'Unlabeled'))
            self.quality.set(next((k for k,v in QUALITY.items() if v==data.get('review_status')),'Pending review'))
            self.notes.set(data.get('notes',''))
            issues=data.get('quality',{}).get('issues',[])
            self.info.set(f"{data['session_id']} / {data['trial_id']} · {data['status']} · {data.get('frame_count',0)} frames\nQuality notes: "+('; '.join(issues) or 'No frame-ID or saturation issues detected; contact and repeatability still require review'))
            if saved_acquisition_mode(data)=='robot_hand_no_fb':
                self.info.set(self.info.get()+'\nAcquisition (no feedback): stage markers indicate prompt times, not observed motion or contact times.')
            self.recording=None
            if hasattr(self,'preview_canvas'):
                self.preview_canvas.figure.clear()
            for child in self.preview.winfo_children():
                child.destroy()
            if data.get('status')=='recording' or not data.get('frame_count'):
                ttk.Label(self.preview,text='The recording is incomplete or has no valid data. Existing raw files are retained.').pack(); return
            source=self.current_folder/('delta.csv' if (self.current_folder/'delta.csv').exists() else 'raw.csv')
            self.recording=load_csv(source)
            self.recording.metadata['_stage_events']=data.get('stage_events',[])
            self.recording.metadata['_acquisition_mode']=saved_acquisition_mode(data)
            delta,_=self.recording.delta(0,min(40,len(self.recording.times)))
            indices=[i for i,_ in recommend_frames(delta,self.recording.times,6)]
            fig=make_contact_sheet(delta,indices,self.recording,PlotOptions(peak=global_peak(delta),show_time=True))
            canvas=FigureCanvasTkAgg(fig,master=self.preview); canvas.get_tk_widget().pack(fill='both',expand=True); canvas.draw_idle()
            self.preview_canvas=canvas
        except Exception as exc:
            self.recording=None; self.info.set('Preview failed: '+str(exc))

    def to_paper(self):
        if self.recording is None:
            return
        self.app.load_recording(self.recording,self.current_folder.name)
        # Add command-phase boundaries to the reviewable candidate list.
        for event in self.recording.metadata.get('_stage_events',[]):
            if event.get('kind') in ('move','release','hold','place'):
                index=self.app.nearest_time(event['time_s'])
                prefix='Motion prompt: ' if self.recording.metadata.get('_acquisition_mode')=='robot_hand_no_fb' else 'Motion command: '
                self.app.keys.setdefault(index,prefix+event['name'])
        self.app.checked=set(self.app.keys); self.app.refresh_keys(); self.app.refresh_timeline()
        self.app.tabs.select(self.app.paper_tab)

    def save(self):
        if self.current_folder is None:
            return
        try:
            save_review(self.current_folder,BALLS[self.ball.get()],QUALITY[self.quality.get()],self.notes.get())
            self.refresh(self.current_folder); self.info.set('Labels and quality saved; raw CSV files unchanged.')
        except Exception as exc:
            messagebox.showerror('Annotations not saved',str(exc),parent=self)

    def delete_trial(self):
        if self.current_folder is None:
            return
        if not messagebox.askyesno('Delete trial',f'Move all raw data and annotations for trial {self.current_folder.name} to trash?\nUse Trash / restore to recover them.',parent=self):
            return
        try:
            removed=self.current_folder
            self.app.engine.trash_trial(self.app.acquisition.output.get(),removed)
            self.current_folder=None; self.recording=None
            if hasattr(self,'preview_canvas'):
                self.preview_canvas.figure.clear()
            for child in self.preview.winfo_children():
                child.destroy()
            ttk.Label(self.preview,text='Trial moved to trash.').pack()
            self.ball.set('Unlabeled'); self.quality.set('Pending review'); self.notes.set('')
            self.refresh(); self.info.set('Trial removed from the experiment list and available in trash. The figure viewer keeps its loaded preview in memory.')
        except Exception as exc:
            messagebox.showerror('Cannot delete',str(exc),parent=self)

    def open_trash(self):
        root=Path(self.app.acquisition.output.get())
        dialog=tk.Toplevel(self); dialog.title('Trial trash'); dialog.geometry('720x360')
        ttk.Label(dialog,text='Restore a trial to its original session. Existing data will not be overwritten.').pack(pady=8)
        listing=ttk.Treeview(dialog,columns=('session','trial','time'),show='headings',selectmode='browse')
        for key,label,width in [('session','Session',180),('trial','Trial',280),('time','Deleted at (UTC)',220)]:
            listing.heading(key,text=label); listing.column(key,width=width)
        listing.pack(fill='both',expand=True,padx=10)
        for path in sorted((root/'.trash').glob('*/trash_origin.json'),reverse=True):
            try:
                meta=json.loads(path.read_text(encoding='utf-8'))
                listing.insert('','end',iid=str(path.parent),values=(meta['session_id'],meta['trial_id'],meta['deleted_utc']))
            except (OSError,ValueError,KeyError):
                continue
        def restore():
            selection=listing.selection()
            if not selection:
                return
            try:
                folder=self.app.engine.restore_trial(root,selection[0])
                listing.delete(selection[0]); self.refresh(folder); self.load_trial(folder)
                self.info.set('Trial restored with raw data and annotations intact.')
            except Exception as exc:
                messagebox.showerror('Cannot restore',str(exc),parent=dialog)
        ttk.Button(dialog,text='Restore selected trial',command=restore).pack(pady=10)


class Workbench(PalmDataViewer):
    def __init__(self,engine=None):
        self.engine=engine or ExperimentEngine(); self.poll_job=None; self.shutdown_started=False
        super().__init__()
        self.title('Robotic Hand Tactile Workbench · Acquisition / Review / Figures')
        self.geometry('1450x1000'); self.minsize(1280,900)
        self.poll_job=self.after(100,self.poll_engine)

    def _build_ui(self,parent=None):
        self.tabs=ttk.Notebook(self); self.tabs.pack(fill='both',expand=True)
        self.acquisition=AcquisitionTab(self.tabs,self); self.tabs.add(self.acquisition,text='  Robot acquisition  ')
        self.robot_hand_no_fb_acquisition=AcquisitionTab(self.tabs,self,robot_hand_no_fb=True); self.tabs.add(self.robot_hand_no_fb_acquisition,text='  Acquisition (no feedback)  ')
        self.review=ReviewTab(self.tabs,self); self.tabs.add(self.review,text='  Trial review and annotation  ')
        self.paper_tab=ttk.Frame(self.tabs); self.tabs.add(self.paper_tab,text='  Figure viewer  ')
        super()._build_ui(self.paper_tab)

    def refresh_timeline(self):
        super().refresh_timeline()
        if self.recording:
            events=self.recording.metadata.get('_stage_events',[])
            for event in events:
                if event.get('kind') in ('move','release','place'):
                    self.timeline_ax.axvline(event['time_s'],color='#6b7280',alpha=.5,linewidth=.5,linestyle='--')
            self.timeline_canvas.draw_idle()

    def poll_engine(self):
        self.poll_job=None
        if self.shutdown_started:
            return
        acquisition=self.robot_hand_no_fb_acquisition if self.engine.acquisition_mode=='robot_hand_no_fb' else self.acquisition
        while True:
            try:
                kind,payload=self.engine.events.get_nowait()
            except queue.Empty:
                break
            if kind in ('sensor_ready','sensor_closed'):
                self.acquisition.sensor_status.set(payload)
            elif kind in ('hand_ready','hand_closed'):
                self.acquisition.hand_status.set(payload)
            elif kind=='phase':
                cue=ROBOT_HAND_NO_FB_CUES.get(payload['kind'],'') if acquisition.robot_hand_no_fb else ('Place the object and move your hand away before the countdown ends.' if payload['kind']=='place' else '')
                acquisition.phase_text.set(f"Stage {payload['index']+1}: {payload['name']}. {cue}")
                if (acquisition.robot_hand_no_fb and acquisition.sound.get()) or (not acquisition.robot_hand_no_fb and payload['kind']=='place'):
                    self.bell()
            elif kind=='trial_finished':
                finished_tab=self.robot_hand_no_fb_acquisition if payload['metadata'].get('acquisition_mode')=='robot_hand_no_fb' else self.acquisition
                finished_tab.phase_text.set('Trial saved. Select the object class and review its quality.')
                finished_tab.progress['value']=100
                self.review.refresh(payload['folder']); self.review.load_trial(payload['folder'])
                if not self.engine.active:
                    self.tabs.select(self.review)
            elif kind in ('error','aborted','trial_finalizing','reference','manual_done','motion_stopped'):
                acquisition.phase_text.set(str(payload))
        self.acquisition.poll()
        self.robot_hand_no_fb_acquisition.poll()
        self.poll_job=self.after(100,self.poll_engine)

    def close(self,confirm=True):
        if self.shutdown_started:
            return
        if confirm and self.engine.hand_ready and not self.engine.hand.simulate:
            if not messagebox.askyesno('Close workbench','Closing stops subsequent commands, saves recorded data, and disconnects devices. It does not automatically open the hand. Continue?',parent=self):
                return
        self.shutdown_started=True; self.stop_play()
        if self.poll_job:
            self.after_cancel(self.poll_job)
        if self.slider_job:
            self.after_cancel(self.slider_job)
        self.acquisition.phase_text.set('Stopping motion and saving data...')
        thread=threading.Thread(target=self.engine.shutdown,daemon=True); thread.start()
        def finish():
            if thread.is_alive():
                self.after(100,finish)
            else:
                self.destroy()
        finish()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Palm experiment workbench; no automatic hardware connection')
    parser.add_argument('--demo',action='store_true',help='Load offline synthetic example; do not connect devices')
    parser.add_argument('csv',nargs='?')
    args=parser.parse_args(); app=Workbench()
    if args.demo:
        app.load_demo(); app.tabs.select(app.paper_tab)
    elif args.csv:
        app.open_file(args.csv); app.tabs.select(app.paper_tab)
    app.mainloop()
