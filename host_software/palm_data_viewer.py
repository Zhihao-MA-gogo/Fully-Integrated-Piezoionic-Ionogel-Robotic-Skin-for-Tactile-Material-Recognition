#!/usr/bin/env python3
"""Offline palm ΔV review, frame selection and Matplotlib publication export."""
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplconfig'))
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from palm_data import DataError, MappingRequired, load_csv, demo_recording, activity, recommend_frames
from palm_plot import PlotOptions, global_peak, make_frame_figure, export_frames


class PalmDataViewer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Palm ΔV Studio · Figure Viewer')
        self.geometry('1380x940'); self.minsize(1080,780)
        ttk.Style(self).theme_use('clam')
        self.recording=None; self.delta=None; self.baseline={}; self.current=0
        self.keys={}; self.checked=set(); self.canvas=None; self.figure=None; self.collection=None
        self.playing=False; self.play_job=None; self.slider_job=None; self.updating_slider=False
        self.status=tk.StringVar(value='Import a continuously recorded CSV file or open the synthetic demo.')
        self.file_info=tk.StringVar(value='No data loaded')
        self.frame_info=tk.StringVar(value='—')
        self.frame_id=tk.StringVar(value=''); self.time_entry=tk.StringVar(value='0')
        self.speed=tk.StringVar(value='1×'); self.key_count=tk.StringVar(value='6')
        self.scale_mode=tk.StringVar(value='Whole recording (recommended)'); self.peak_var=tk.StringVar(value='1.0')
        self.rotation=tk.StringVar(value='90'); self.cmap=tk.StringVar(value='Blue–white–red')
        self.outline=tk.BooleanVar(value=True); self.colorbar=tk.BooleanVar(value=True)
        self.transparent=tk.BooleanVar(value=False); self.show_time=tk.BooleanVar(value=False)
        self.width_mm=tk.StringVar(value='89'); self.format_svg=tk.BooleanVar(value=True)
        self.format_pdf=tk.BooleanVar(value=True); self.format_png=tk.BooleanVar(value=True)
        self.contact_sheet=tk.BooleanVar(value=True)
        self.reference_start=tk.StringVar(value='1'); self.reference_stop=tk.StringVar(value='40')
        self.last_export=None
        self._build_ui()
        self.protocol('WM_DELETE_WINDOW',self.close)

    def _build_ui(self,parent=None):
        parent=parent or self
        toolbar=ttk.Frame(parent,padding=(12,10)); toolbar.pack(fill='x')
        ttk.Button(toolbar,text='Import CSV',command=self.open_file).pack(side='left')
        ttk.Button(toolbar,text='Synthetic demo',command=self.load_demo).pack(side='left',padx=7)
        ttk.Label(toolbar,textvariable=self.file_info).pack(side='left',padx=12)
        body=ttk.Frame(parent,padding=(12,0,12,8)); body.pack(fill='both',expand=True)
        body.columnconfigure(0,weight=1); body.columnconfigure(1,weight=0)
        body.rowconfigure(0,weight=1)
        left=ttk.Frame(body); left.grid(row=0,column=0,sticky='nsew',padx=(0,10))
        left.rowconfigure(0,weight=1); left.columnconfigure(0,weight=1)
        self.preview=ttk.Frame(left); self.preview.grid(row=0,column=0,sticky='nsew')
        ttk.Label(self.preview,text='Import data to display the palm ΔV heatmap\nExported figures omit electrode numbers',anchor='center').pack(fill='both',expand=True)
        ttk.Label(left,textvariable=self.frame_info,font=('TkDefaultFont',11,'bold')).grid(row=1,column=0,sticky='w',pady=(6,4))
        self.timeline_fig=Figure(figsize=(8,1.7),dpi=100,facecolor='white')
        self.timeline_ax=self.timeline_fig.add_axes([.085,.29,.89,.64])
        self.timeline_ax.set_xlabel('Time (s)'); self.timeline_ax.set_ylabel('ΔV (V)')
        self.timeline_canvas=FigureCanvasTkAgg(self.timeline_fig,master=left)
        self.timeline_canvas.get_tk_widget().configure(height=170)
        self.timeline_canvas.get_tk_widget().grid(row=2,column=0,sticky='ew')
        self.timeline_canvas.mpl_connect('button_press_event',self.timeline_click)
        self.slider=ttk.Scale(left,from_=0,to=1,command=self.slider_changed)
        self.slider.grid(row=3,column=0,sticky='ew',pady=3)
        nav=ttk.Frame(left); nav.grid(row=4,column=0,sticky='ew',pady=4)
        ttk.Button(nav,text='◀ Previous',command=lambda:self.step(-1)).pack(side='left')
        self.play_button=ttk.Button(nav,text='▶ Play',command=self.toggle_play)
        self.play_button.pack(side='left',padx=4)
        ttk.Button(nav,text='Next ▶',command=lambda:self.step(1)).pack(side='left')
        ttk.Combobox(nav,textvariable=self.speed,values=('0.25×','0.5×','1×','2×','4×'),width=6,state='readonly').pack(side='left',padx=8)
        ttk.Label(nav,text='Frame ID').pack(side='left',padx=(8,3))
        entry=ttk.Entry(nav,textvariable=self.frame_id,width=8); entry.pack(side='left'); entry.bind('<Return>',lambda e:self.goto_frame())
        ttk.Button(nav,text='Go to',command=self.goto_frame).pack(side='left',padx=3)
        times=ttk.Frame(left); times.grid(row=5,column=0,sticky='w',pady=4)
        ttk.Label(times,text='Time / s').pack(side='left')
        entry=ttk.Entry(times,textvariable=self.time_entry,width=11); entry.pack(side='left',padx=5); entry.bind('<Return>',lambda e:self.goto_time())
        ttk.Button(times,text='Go to time',command=self.goto_time).pack(side='left')
        ttk.Label(times,text='Drag the time slider or click the trace below to browse the recording').pack(side='left',padx=12)

        tabs=ttk.Notebook(body,width=385); tabs.grid(row=0,column=1,sticky='nsew')
        keytab=ttk.Frame(tabs,padding=10); styletab=ttk.Frame(tabs,padding=12); datatab=ttk.Frame(tabs,padding=12)
        tabs.add(keytab,text='Key frames'); tabs.add(styletab,text='Plot and export'); tabs.add(datatab,text='Data and reference')
        controls=ttk.Frame(keytab); controls.pack(fill='x')
        ttk.Label(controls,text='Frame count').pack(side='left')
        ttk.Spinbox(controls,from_=2,to=16,textvariable=self.key_count,width=4).pack(side='left',padx=5)
        ttk.Button(controls,text='Suggest frames',command=self.auto_keys).pack(side='left')
        ttk.Label(keytab,text='Suggestions are candidates, not annotated grasp stages.\nClick a row to view it; use the Select column to include it in exports.',wraplength=345).pack(fill='x',pady=8)
        self.tree=ttk.Treeview(keytab,columns=('export','row','id','time','why'),show='headings',height=13,selectmode='browse')
        for name,label,width in [('export','Select',55),('row','Index',40),('id','Frame ID',70),('time','Time / s',61),('why','Selection reason',150)]:
            self.tree.heading(name,text=label); self.tree.column(name,width=width,minwidth=width,stretch=name=='why')
        self.tree.pack(fill='both',expand=True)
        self.tree.bind('<<TreeviewSelect>>',self.key_selected)
        self.tree.bind('<Button-1>',self.key_clicked)
        row=ttk.Frame(keytab); row.pack(fill='x',pady=8)
        ttk.Button(row,text='Add frame',command=self.add_current).pack(side='left')
        ttk.Button(row,text='Remove',command=self.remove_key).pack(side='left',padx=4)
        ttk.Button(row,text='Select all',command=self.check_all).pack(side='left')
        ttk.Button(keytab,text='Export current frame',command=lambda:self.export(False)).pack(fill='x',pady=3)
        ttk.Button(keytab,text='Export selected frames',command=lambda:self.export(True)).pack(fill='x',pady=3)
        ttk.Label(keytab,text='All frames share one color scale. SVG and PDF exports are vector graphics.',wraplength=340).pack(fill='x',pady=(8,2))

        def combo(parent,label,var,values):
            ttk.Label(parent,text=label).pack(anchor='w',pady=(8,2))
            widget=ttk.Combobox(parent,textvariable=var,values=values,state='readonly')
            widget.pack(fill='x'); return widget
        combo(styletab,'Color scale',self.scale_mode,('Whole recording (recommended)','Fixed range'))
        row=ttk.Frame(styletab); row.pack(fill='x',pady=5)
        ttk.Label(row,text='Symmetric range ±').pack(side='left')
        ttk.Entry(row,textvariable=self.peak_var,width=11).pack(side='left',padx=5)
        ttk.Label(row,text='V').pack(side='left')
        combo(styletab,'Clockwise rotation / °',self.rotation,('0','90','180','270'))
        combo(styletab,'Colors (centered at zero; signs retained)',self.cmap,('Blue–white–red','Purple–white–orange'))
        for text,var in [('Show palm outline',self.outline),('Show ΔV color bar',self.colorbar),
                         ('Export transparent background',self.transparent),('Show time in exports (no electrode numbers)',self.show_time)]:
            ttk.Checkbutton(styletab,text=text,variable=var).pack(anchor='w',pady=4)
        row=ttk.Frame(styletab); row.pack(fill='x',pady=8)
        ttk.Label(row,text='Single-frame width / mm').pack(side='left')
        ttk.Entry(row,textvariable=self.width_mm,width=8).pack(side='left',padx=5)
        ttk.Button(styletab,text='Apply plot settings',command=self.apply_style).pack(fill='x',pady=7)
        ttk.Separator(styletab).pack(fill='x',pady=8)
        ttk.Label(styletab,text='Export formats').pack(anchor='w')
        row=ttk.Frame(styletab); row.pack(fill='x',pady=4)
        for text,var in [('SVG',self.format_svg),('PDF',self.format_pdf),('PNG 600 dpi',self.format_png)]:
            ttk.Checkbutton(row,text=text,variable=var).pack(side='left')
        ttk.Checkbutton(styletab,text='Include a contact sheet in batch exports',variable=self.contact_sheet).pack(anchor='w',pady=5)
        ttk.Label(styletab,text='Exports include selected-frame values as CSV and plot settings as JSON.\nNo interpolation, smoothing, or per-frame normalization is applied.',wraplength=345).pack(fill='x',pady=10)

        self.data_details=tk.Text(datatab,width=40,height=15,wrap='word',relief='flat',background='#f1f5f9')
        self.data_details.pack(fill='both',expand=True)
        ttk.Label(datatab,text='Voltage → ΔV: select an unloaded reference interval',wraplength=340).pack(anchor='w',pady=(12,4))
        row=ttk.Frame(datatab); row.pack(fill='x')
        ttk.Label(row,text='Record index').pack(side='left')
        ttk.Entry(row,textvariable=self.reference_start,width=7).pack(side='left',padx=4)
        ttk.Label(row,text='to').pack(side='left')
        ttk.Entry(row,textvariable=self.reference_stop,width=7).pack(side='left',padx=4)
        self.reference_button=ttk.Button(datatab,text='Recalculate ΔV using the interval mean',command=self.apply_reference)
        self.reference_button.pack(fill='x',pady=7)
        ttk.Label(datatab,text='Indices start at 1; the end frame is included.\nRecorded ΔV files are used directly without subtracting another reference.',wraplength=345).pack(fill='x')
        ttk.Label(parent,textvariable=self.status,anchor='w',padding=(12,7),wraplength=1250).pack(fill='x')

    def ask_mapping(self):
        dialog=tk.Toplevel(self); dialog.title('Confirm CSV channel mapping'); dialog.transient(self); dialog.grab_set()
        choice=tk.StringVar(value='physical'); result=[]
        ttk.Label(dialog,text='This file has no palm mapping marker. Select what the PAD columns represent:',padding=15).pack()
        ttk.Radiobutton(dialog,text='Physical palm numbering: Pad01 is physical palm PAD01',variable=choice,value='physical').pack(anchor='w',padx=15,pady=5)
        ttk.Radiobutton(dialog,text='Legacy square-array CSV: reorder using C1/R8 → PAD01',variable=choice,value='legacy_stream').pack(anchor='w',padx=15,pady=5)
        def accept():
            result.append(choice.get()); dialog.destroy()
        ttk.Button(dialog,text='Import with this mapping',command=accept).pack(pady=15)
        self.wait_window(dialog)
        return result[0] if result else None

    def open_file(self,path=None):
        if path is None:
            path=filedialog.askopenfilename(title='Import continuous acquisition CSV',filetypes=[('CSV','*.csv'),('All files','*.*')])
        if not path:
            return
        self.stop_play()
        self.status.set('Reading CSV...'); self.update_idletasks()
        try:
            try:
                recording=load_csv(path)
            except MappingRequired:
                order=self.ask_mapping()
                if order is None:
                    self.status.set('Import cancelled'); return
                recording=load_csv(path,order)
            self.load_recording(recording,Path(path).name)
        except (OSError,DataError) as exc:
            self.status.set('Import failed; previously loaded data retained.')
            messagebox.showerror('Cannot import',str(exc),parent=self)

    def load_demo(self):
        self.load_recording(demo_recording(),'Synthetic demo · Not experimental data')

    def load_recording(self,recording,label='Data loaded'):
        self.stop_play()
        self.recording=recording
        self.reference_start.set('1'); self.reference_stop.set(str(min(40,len(recording.times))))
        self.delta,self.baseline=recording.delta(0,min(40,len(recording.times)))
        self.current=0; self.keys={}; self.checked=set()
        self.scale_mode.set('Whole recording (recommended)'); self.peak_var.set(f'{global_peak(self.delta):.9g}')
        self.file_info.set(f'{label[:52]}   |   {len(recording.times):,} frames   |   {int(recording.present.sum())}/64 PADs')
        self.slider.configure(from_=float(recording.times[0]),to=float(recording.times[-1]) if len(recording.times)>1 else float(recording.times[0])+.025)
        self.reference_button.configure(state='disabled' if recording.kind=='delta' else 'normal')
        self.refresh_details()
        self.rebuild_preview(); self.auto_keys(); self.show_frame(0)
        note='Loaded recorded ΔV directly.' if recording.kind=='delta' else 'The mean of up to the first 40 frames is a provisional reference. Confirm an unloaded interval under Data and reference.'
        if recording.warnings:
            note+=' '+recording.warnings[0]
        self.status.set(note)

    def refresh_details(self):
        r=self.recording
        info=[f'Frames: {len(r.times)}',f'Time: {r.times[0]:.6g}–{r.times[-1]:.6g} s',
              f'Available channels: {int(r.present.sum())}/64',f'Data type: {"Recorded ΔV" if r.kind=="delta" else "Voltage; reference required"}',
              f'Mapping: {"Physical palm PADs" if r.channel_order=="physical" else "Legacy stream reordered"}',
              'Time is the CSV host timestamp, not the exact FPGA sampling time.',
              'Colors represent ΔV (V), not pressure units without calibration.',
              f'Reference: {self.baseline.get("method")} {self.baseline.get("rows_1based", "")}',
              '',*r.warnings]
        self.data_details.configure(state='normal'); self.data_details.delete('1.0','end')
        self.data_details.insert('end','\n\n'.join(info)); self.data_details.configure(state='disabled')

    def options(self):
        peak=global_peak(self.delta) if self.scale_mode.get().startswith('Whole recording') else float(self.peak_var.get())
        width=float(self.width_mm.get())
        if not np.isfinite(peak) or peak<=0 or not np.isfinite(width) or not 30<=width<=300:
            raise ValueError('The color range must be positive and the figure width must be 30–300 mm.')
        return PlotOptions(peak,int(self.rotation.get()),'RdBu_r' if self.cmap.get()=='Blue–white–red' else 'PuOr_r',
                           self.outline.get(),self.colorbar.get(),self.transparent.get(),self.show_time.get(),width)

    def apply_style(self):
        if self.recording is None:
            return
        try:
            self.options(); self.rebuild_preview()
            self.status.set('Plot settings applied; numerical data unchanged.')
        except ValueError as exc:
            messagebox.showerror('Plot settings',str(exc),parent=self)

    def rebuild_preview(self):
        options=self.options(); self.peak_var.set(f'{options.peak:.9g}')
        for child in self.preview.winfo_children():
            child.destroy()
        if self.figure is not None:
            self.figure.clear()
        title=f'{self.recording.times[self.current]:.3f} s' if options.show_time else ''
        self.figure,self.collection=make_frame_figure(self.delta[self.current],options,title,self.recording.demo)
        self.canvas=FigureCanvasTkAgg(self.figure,master=self.preview)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.canvas.draw_idle()

    def show_frame(self,index):
        if self.recording is None:
            return
        index=max(0,min(len(self.delta)-1,int(index))); self.current=index
        self.collection.set_array(np.ma.masked_invalid(self.delta[index]))
        if self.show_time.get():
            self.figure.axes[0].set_title(f'{self.recording.times[index]:.3f} s',fontsize=7,pad=5)
        self.canvas.draw_idle()
        r=self.recording; value=self.delta[index]
        self.frame_info.set(f'Record {index+1}/{len(self.delta)}   ·   Frame ID {r.frame_ids[index]}   ·   {r.times[index]:.4f} s   ·   ΔV {np.nanmin(value):+.4g} to {np.nanmax(value):+.4g} V')
        self.frame_id.set(str(r.frame_ids[index])); self.time_entry.set(f'{r.times[index]:.6g}')
        self.updating_slider=True; self.slider.set(float(r.times[index])); self.updating_slider=False
        if hasattr(self,'cursor'):
            self.cursor.set_xdata([r.times[index]]*2); self.timeline_canvas.draw_idle()

    def refresh_timeline(self):
        ax=self.timeline_ax; ax.clear()
        r=self.recording; rms=activity(self.delta)
        ax.plot(r.times,rms,color='#2166ac',linewidth=1,label='Spatial RMS')
        ax.plot(r.times,np.nanmax(np.abs(self.delta),axis=1),color='#888888',linewidth=.7,alpha=.85,label='Max |ΔV|')
        indices=sorted(self.keys)
        if indices:
            ax.scatter(r.times[indices],rms[indices],s=18,color='#b35f35',zorder=4,label='Key frames')
        self.cursor=ax.axvline(r.times[self.current],color='#c33b35',linewidth=.9)
        ax.set_xlabel('Time (s)',fontsize=8); ax.set_ylabel('ΔV (V)',fontsize=8)
        ax.tick_params(labelsize=7); ax.legend(loc='upper right',fontsize=7,frameon=False,ncol=3)
        ax.grid(axis='y',alpha=.18)
        if len(r.times)>1 and r.times[-1]>r.times[0]:
            ax.set_xlim(r.times[0],r.times[-1])
        self.timeline_canvas.draw_idle()

    def nearest_time(self,value):
        times=self.recording.times
        right=int(np.searchsorted(times,value)); right=min(right,len(times)-1)
        return right if right==0 or abs(times[right]-value)<abs(times[right-1]-value) else right-1

    def slider_changed(self,value):
        if self.recording is None or self.updating_slider:
            return
        self.stop_play()
        if self.slider_job is not None:
            self.after_cancel(self.slider_job)
        self.slider_job=self.after(20,lambda:self._seek_slider(float(value)))

    def _seek_slider(self,value):
        self.slider_job=None; self.show_frame(self.nearest_time(value))

    def timeline_click(self,event):
        if self.recording is not None and event.inaxes==self.timeline_ax and event.xdata is not None:
            self.stop_play(); self.show_frame(self.nearest_time(event.xdata))

    def step(self,amount):
        self.stop_play(); self.show_frame(self.current+amount)

    def goto_frame(self):
        if self.recording is None:
            return
        try:
            frame=int(self.frame_id.get()); matches=np.flatnonzero(self.recording.frame_ids==frame)
            if not len(matches):
                raise ValueError('This frame ID is absent from the recording; a frame may have been dropped.')
            index=int(matches[0])
            if len(matches)>1:
                rows=', '.join(str(i+1) for i in matches[:15])
                row=simpledialog.askinteger('Duplicate frame ID',f'This frame ID occurs at record indices: {rows}\nEnter the record index to view:',parent=self)
                if row is None:
                    return
                if row-1 not in matches:
                    raise ValueError('The selected record index does not match this frame ID.')
                index=row-1
            self.stop_play(); self.show_frame(index)
        except ValueError as exc:
            messagebox.showerror('Cannot locate frame',str(exc),parent=self)

    def goto_time(self):
        if self.recording is None:
            return
        try:
            value=float(self.time_entry.get())
            if not np.isfinite(value) or not self.recording.times[0]<=value<=self.recording.times[-1]:
                raise ValueError('The time is outside this recording.')
            self.stop_play(); self.show_frame(self.nearest_time(value))
        except ValueError as exc:
            messagebox.showerror('Cannot locate frame',str(exc),parent=self)

    def toggle_play(self):
        if self.recording is None:
            return
        if self.playing:
            self.stop_play(); return
        if self.current>=len(self.delta)-1:
            self.show_frame(0)
        self.playing=True; self.play_button.configure(text='❚❚ Pause')
        self.play_wall=time.perf_counter(); self.play_time=float(self.recording.times[self.current])
        self._tick()

    def _tick(self):
        self.play_job=None
        if not self.playing:
            return
        now=time.perf_counter()
        self.play_time+=(now-self.play_wall)*float(self.speed.get().rstrip('×'))
        self.play_wall=now
        self.show_frame(self.nearest_time(self.play_time))
        if self.play_time>=self.recording.times[-1]:
            self.show_frame(len(self.delta)-1); self.stop_play(); return
        self.play_job=self.after(25,self._tick)

    def stop_play(self):
        self.playing=False
        if self.play_job is not None:
            self.after_cancel(self.play_job); self.play_job=None
        if hasattr(self,'play_button'):
            self.play_button.configure(text='▶ Play')

    def auto_keys(self):
        if self.recording is None:
            return
        try:
            count=int(self.key_count.get())
            if not 2<=count<=16:
                raise ValueError('The number of suggested frames must be 2–16.')
            self.keys=dict(recommend_frames(self.delta,self.recording.times,count)); self.checked=set(self.keys)
            self.refresh_keys(); self.refresh_timeline()
        except ValueError as exc:
            messagebox.showerror('Key frames',str(exc),parent=self)

    def refresh_keys(self):
        self.tree.delete(*self.tree.get_children())
        for index,reason in sorted(self.keys.items()):
            self.tree.insert('', 'end',iid=str(index),values=('✓' if index in self.checked else '',index+1,
                             int(self.recording.frame_ids[index]),f'{self.recording.times[index]:.3f}',reason))

    def key_selected(self,event=None):
        selected=self.tree.selection()
        if selected:
            self.stop_play(); self.show_frame(int(selected[0]))

    def key_clicked(self,event):
        row=self.tree.identify_row(event.y)
        if row and self.tree.identify_column(event.x)=='#1':
            index=int(row)
            if index in self.checked:
                self.checked.remove(index)
            else:
                self.checked.add(index)
            self.tree.set(row,'export','✓' if index in self.checked else '')

    def add_current(self):
        if self.recording is not None:
            self.keys[self.current]='Manual selection'; self.checked.add(self.current)
            self.refresh_keys(); self.refresh_timeline()

    def remove_key(self):
        selected=self.tree.selection()
        if selected:
            index=int(selected[0]); self.keys.pop(index,None); self.checked.discard(index)
            self.refresh_keys(); self.refresh_timeline()

    def check_all(self):
        self.checked=set(self.keys); self.refresh_keys()

    def apply_reference(self):
        if self.recording is None or self.recording.kind=='delta':
            return
        try:
            start=int(self.reference_start.get())-1; stop=int(self.reference_stop.get())
            delta,baseline=self.recording.delta(start,stop)
            self.stop_play(); self.delta=delta; self.baseline=baseline
            self.rebuild_preview(); self.auto_keys(); self.refresh_details(); self.show_frame(self.current)
            self.status.set('ΔV recalculated using the selected reference interval; key-frame suggestions updated.')
        except ValueError as exc:
            messagebox.showerror('Reference interval',str(exc),parent=self)

    def export(self,batch=False,destination=None):
        if self.recording is None:
            return
        self.stop_play()
        try:
            options=self.options()
            indices=sorted(self.checked) if batch else [self.current]
            if not indices:
                raise ValueError('Use the Select column in the key-frame list to choose frames for export.')
            formats=[name for name,var in [('svg',self.format_svg),('pdf',self.format_pdf),('png',self.format_png)] if var.get()]
            if not formats:
                raise ValueError('Select at least one format under Plot and export.')
            if destination is None:
                destination=filedialog.askdirectory(title='Select export folder (a separate subfolder will be created)')
            if not destination:
                return
            self.status.set('Exporting vector figures and source data...'); self.update_idletasks()
            self.last_export=export_frames(destination,self.recording,self.delta,indices,options,self.baseline,
                                           formats,self.contact_sheet.get(),self.keys)
            self.status.set(f'Exported {len(indices)} frames: {self.last_export}')
        except (OSError,ValueError) as exc:
            messagebox.showerror('Export failed',str(exc),parent=self)

    def close(self):
        self.stop_play()
        if self.slider_job is not None:
            self.after_cancel(self.slider_job)
        self.destroy()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Offline palm ΔV figure studio')
    parser.add_argument('csv',nargs='?'); parser.add_argument('--demo',action='store_true')
    args=parser.parse_args()
    app=PalmDataViewer()
    if args.csv:
        app.after(100,lambda:app.open_file(args.csv))
    elif args.demo:
        app.after(100,app.load_demo)
    app.mainloop()
