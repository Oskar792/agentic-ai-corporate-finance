#!/usr/bin/env python3
"""Reproduce Figures 1–14 of the thesis, including the added S3 reviewer figure.

Data are transcribed or reconstructed from the published thesis draft, not raw
run files. See DATA_NOTES.md. Figure 12 uses Table 11 and the first Case 5
S3 run accuracy reported in Section 4.4.2 of the 2026-11-30 thesis PDF.
No internet access or external data needed.
Usage: python recreate_figures.py [--outdir figures] [--formats png svg] [--dpi 600]
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

SYSTEMS = ['S0', 'S1', 'S2', 'S3']
SYSTEM_COLORS = {'S0':'#1f77b4','S1':'#ff7f0e','S2':'#2ca02c','S3':'#d62728'}
COLORS = [SYSTEM_COLORS[s] for s in SYSTEMS]
# Retain original Matplotlib palette and viridis heatmaps; use paper typography.
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9,
    'axes.titlesize': 10, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5, 'legend.title_fontsize': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'axes.edgecolor': '#555555',
    'xtick.major.width': .65, 'ytick.major.width': .65,
    'grid.color': '#dddddd', 'grid.linewidth': .5, 'grid.alpha': .65,
    'axes.axisbelow': True, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'svg.fonttype': 'none', 'pdf.fonttype': 42,
})

# Figure 2: number of correct fields aggregated across three runs, by component.
# Columns S0–S3, rows inputs / calculations / multiples / valuation.
C1_COUNTS = np.array([[49,67,88,85],[15,34,42,35],[6,8,23,19],[0,2,18,14]])
C1_N = np.array([30,15,8,6])
assert np.array_equal(C1_COUNTS.sum(axis=0), [70,111,171,153])
C1_ACCURACY = 100*C1_COUNTS/(3*C1_N[:,None])
# Figure 3: exact percentages, Case 2 has 100 fields per run.
C2_RUNS = np.array([[100,100,44,100],[100,100,100,100],[100,100,100,100]])
# Figure 4: aggregate ordinal points across the three runs; divide by three.
C3_RUBRIC = np.array([[6,6,8,8],[6,6,6,6],[6,6,6,6],[4,9,4,8],
                      [9,9,9,9],[6,6,6,6],[6,9,9,9],[4,9,9,9],
                      [6,6,7,8],[4,9,7,9]])/3
assert np.allclose(C3_RUBRIC.sum(axis=0), [19,25,71/3,26])
C3_LABELS = ['Source quality','Economic reasoning','Assumption plausibility',
             'Internal consistency','Scenario differentiation','Memo: EBITDA treatment',
             'Memo: debt treatment','Memo: working capital','Risk prioritization','Mitigation judgment']
# Figures 5–6: exact counts and Table 6 accuracy denominators.
C4_ERRORS = np.array([[7,7,0],[14,7,2]])
C4_ACCURACY = 100*np.array([[281,158,27],[274,158,25],[288,165,27],[288,165,27]])/np.array([288,165,27])
# Figures 7–8: Table 7, exact counts and three-run score totals.
C5_ACCURACY = 100*np.array([[806,156],[808,141],[775,140],[695,100]])/np.array([840,156])
C5_QUALITY = np.array([[76,83],[68,72],[60,64],[37,31]])/3
# Figures 9, 13: exact reported values to two decimals (Tables 8 and 12).
EQUAL = np.array([84.02,90.81,94.04,93.84])
WEIGHTED = np.array([90.01,94.44,93.69,91.60])
RUNTIME = np.array([81.46,186.60,318.87,430.81])
# Figure 10: mutually exclusive counts; primary structured benchmark only.
OUTCOMES = np.array([[505,75,128],[1144,0,56],[1579,53,0],[1131,21,0],[3084,276,0]])
assert np.array_equal(OUTCOMES.sum(axis=1),12*np.array([59,100,136,96,280]))
assert OUTCOMES.sum()==8052
# Figure 11: published sample SD (percentage points), transcribed from figure.
SD = np.array([[19.64,2.94,4.48,0],[0,0,32.33,0],[6.25,0,0,0],
               [4.21,8.42,0,0],[1.97,5.98,5.08,10.45]])
# Figure 12: net changes from Table 11 and Section 4.4.2.
# Case 5 Run 1 had 244 correct fields before review and 198 after review
# (87.14% and 70.71% of 280 fields, respectively).
REVIEW_CASE1 = 16 - 8
REVIEW_CASE2 = 1 - 0
REVIEW_CASE5 = 12 - 50
REVIEW_CASE5_RUN1 = 198 - 244
REVIEW_NET = np.array([REVIEW_CASE1, REVIEW_CASE2, REVIEW_CASE5_RUN1,
                       REVIEW_CASE5 - REVIEW_CASE5_RUN1])
REVIEW_TOTAL = int(REVIEW_NET.sum())
REVIEW_OTHER_RUNS = REVIEW_TOTAL - REVIEW_CASE5_RUN1
assert REVIEW_TOTAL == -29 and REVIEW_OTHER_RUNS == 17
# Figure 14: Table 13, exploratory indices, not experimental performance.
AUTOMATION = np.array([[3,3.25],[4.25,2.5],[3.25,3.25],[2.75,4],[2,4.5]])


def axes(size=(7.0,3.25)):
    return plt.subplots(figsize=size, layout='constrained')


def legend(ax, ncol, title=None):
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.015), ncol=ncol,
              frameon=False, title=title, handlelength=1.4, columnspacing=1.3)


def grouped(categories, values, labels, ylabel, ylim, ticks, decimals=0,
            suffix='%', title=None, size=(7.0,3.25)):
    fig,ax=axes(size)
    x=np.arange(len(categories)); width=.80/len(labels)
    for i, label in enumerate(labels):
        bars=ax.bar(x+(i-(len(labels)-1)/2)*width, values[:,i],width,
                    color=COLORS[i],label=label,linewidth=0)
        ax.bar_label(bars,labels=[f'{v:.{decimals}f}{suffix}' for v in values[:,i]],
                     padding=2,fontsize=7.4)
    ax.set(xticks=x,xticklabels=categories,ylabel=ylabel,ylim=ylim,yticks=ticks)
    ax.grid(axis='y'); ax.tick_params(axis='x',length=0)
    legend(ax,len(labels),title)
    return fig




def grouped_by_system(categories, values_by_system, ylabel, ylim, ticks, decimals=0,
                      suffix='%', size=(7.0,3.25), legend_title='AI configuration'):
    """Grouped bars where the four systems are the colored series."""
    fig,ax=axes(size)
    x=np.arange(len(categories)); width=.80/len(SYSTEMS)
    for i, s in enumerate(SYSTEMS):
        vals = values_by_system[i]
        bars=ax.bar(x+(i-(len(SYSTEMS)-1)/2)*width, vals, width,
                    color=SYSTEM_COLORS[s], label=s, linewidth=0)
        ax.bar_label(bars, labels=[f'{v:.{decimals}f}{suffix}' for v in vals],
                     padding=2, fontsize=7.4)
    ax.set(xticks=x, xticklabels=categories, ylabel=ylabel, ylim=ylim, yticks=ticks)
    ax.grid(axis='y'); ax.tick_params(axis='x', length=0)
    legend(ax, len(SYSTEMS), legend_title)
    return fig

def heatmap(data, rows, title, clabel, vmax, size, ticks=None, xlabel='AI configuration'):
    fig,ax=axes(size)
    im=ax.imshow(data,cmap='viridis',vmin=0,vmax=vmax,aspect='auto',interpolation='nearest')
    ax.set(xticks=np.arange(4),xticklabels=SYSTEMS,yticks=np.arange(len(rows)),yticklabels=rows,
           xlabel=xlabel,title=title)
    for (r,c),v in np.ndenumerate(data):
        rgb=im.cmap(im.norm(v))[:3]
        linear=[x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in rgb]
        lum=np.dot(linear,[.2126,.7152,.0722])
        color='white' if lum<.179 else 'black'
        ax.text(c,r,f'{v:.2f}',ha='center',va='center',fontsize=8.2,color=color)
    cb=fig.colorbar(im,ax=ax,pad=.035,shrink=.96,ticks=ticks)
    cb.set_label(clabel)
    return fig


def architecture():
    """Figure 1: editable vector schematic, simplified icons but same topology."""
    fig,ax=plt.subplots(figsize=(12,5.65),layout='constrained')
    ax.set(xlim=(0,12),ylim=(0,5.65)); ax.axis('off')
    navy='#293e53'; pale='#d5e5f1'; purple='#e5e0f1'; edge='#7890a2'
    def box(x,y,w,h,t,fc='white',ec=edge,fs=9,tc='#18232c',bold=False):
        p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025,rounding_size=0.055',
                         facecolor=fc,edgecolor=ec,linewidth=.7)
        ax.add_patch(p); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,
                                  color=tc,weight='bold' if bold else 'normal')
    def arrow(x1,y1,x2,y2,both=False):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='<|-|>' if both else '-|>',
                                    mutation_scale=9,color=navy,linewidth=.9,shrinkA=1,shrinkB=1))
    heads=['S0 – Single-Pass\nSearch-Augmented LLM','S1 – Tool-Augmented LLM',
           'S2 – Research Agent with\nStructured Workflow','S3 – Verified Research Agent']
    notes=[['Single model invocation','Access: Web Search','No predefined workflow'],
           ['Single model invocation','Access: Web Search + Code Interpreter','No predefined workflow'],
           ['Multi-stage workflow (9 invocations)','Specialized stages: planning, research,','extraction, calculation, finalization','Access: Web Search + Code Interpreter'],
           ['Structured workflow + separate verification','Reviewer: ACCEPT / REJECT','One correction step for rejected outputs','Access: Web Search + Code Interpreter']]
    for i in range(4):
        x=.07+3*i
        box(x,.70,2.86,4.82,'',fc='#fbfcfd',ec='#d8e0e7')
        box(x,5.00,2.86,.54,heads[i],fc=navy,ec=navy,tc='white',fs=10.8,bold=True)
        ax.plot([x+.15,x+2.71],[1.65,1.65],color='#c4cdd5',lw=.7)
        for j,t in enumerate(notes[i]):
            prefix='  ' if i==2 and j==2 else '▪ '
            ax.text(x+.17,1.46-.20*j,prefix+t,fontsize=7.8,va='center',color='#18232c')
    for i in [0,1]:
        x=.07+3*i
        box(x+.10,3.40,.58,.48,'Task',fs=8.5)
        box(x+.91,3.23,1.02,.82,'LM\n(gpt-5.6-terra)',fc=pale,fs=8.0,bold=True)
        box(x+2.17,3.40,.58,.48,'Result',fs=8.5)
        arrow(x+.68,3.64,x+.91,3.64); arrow(x+1.93,3.64,x+2.17,3.64)
        tool='Web Search' if i==0 else 'Web Search\nCode Interpreter (Python)'
        box(x+.59,2.23,1.66,.55,tool,fc='#e9f1f7',fs=8.5)
        arrow(x+1.42,2.78,x+1.42,3.23,True)
    x=6.07; cx=x+1.18
    steps=[('Task',4.63,.30),('Planning',4.13,.31),('Research (×5)',3.70,.31),
           ('Normalization & Extraction',3.27,.31),('Calculation',2.84,.31),
           ('Finalization',2.41,.31),('Result',1.83,.31)]
    for j,(t,y,h) in enumerate(steps):
        w=1.80 if j not in [0,6] else 1.03
        box(cx-w/2,y,w,h,t,fc=pale if j not in [0,6] else 'white',fs=8.3)
        if j: arrow(cx,steps[j-1][1],cx,y+h)
    ax.plot([x+2.16,x+2.22,x+2.22,x+2.16],[4.44,4.44,2.40,2.40],color=edge,lw=.8)
    ax.text(x+2.27,3.42,'Predefined\nworkflow\n(9 calls)',ha='left',va='center',fontsize=7.6)
    x=9.07; cx=x+1.35
    box(cx-.53,4.63,1.06,.30,'Task',fs=8.3)
    box(cx-.91,4.00,1.82,.48,'Analyst workflow\n(standard architecture, as in S2)',fc=pale,fs=8.3,bold=True)
    box(cx-.91,3.42,1.82,.41,'Review\n(ACCEPT / REJECT)',fc=purple,fs=8.5)
    box(x+1.02,2.70,1.48,.47,'Correction\n(recalculate\naffected outputs)',fc=pale,fs=7.4)
    box(cx-.91,2.23,1.82,.32,'Finalization',fc=pale,fs=8.5)
    box(cx-.53,1.80,1.06,.30,'Result',fs=8.5)
    arrow(cx,4.63,cx,4.43); arrow(cx,4.03,cx,3.83)
    arrow(x+1.76,3.42,x+1.76,3.17); ax.text(x+1.81,3.30,'REJECT',fontsize=7,va='center')
    arrow(x+.44,3.42,x+.44,2.55); ax.text(x+.36,3.02,'ACCEPT',fontsize=7,ha='right')
    arrow(x+1.76,2.70,x+1.76,2.55); arrow(cx,2.23,cx,2.10)
    ax.text(x+2.65,4.0,'12 calls',fontsize=8.1,ha='center',rotation=90,va='center')
    arrow(.22,.49,11.76,.49)
    ax.text(6,.30,'Increasing architectural complexity (S0 → S3)',ha='center',fontsize=9,style='italic')
    ax.text(6,.06,'LM: Language model  |  Web Search: external information retrieval  |  Code Interpreter: numerical computation (Python)',ha='center',fontsize=8.0)
    return fig


def fig5():
    fig,ax=axes((6.6,3.2)); x=np.arange(2); bottom=np.zeros(2)
    labels=['Part A: controlled model','Part B: derived outputs','Part B: categorical decisions']
    for i in range(3):
        bars=ax.bar(x,C4_ERRORS[:,i],.62,bottom=bottom,color=COLORS[i],label=labels[i])
        ax.bar_label(bars,labels=[str(v) if v else '' for v in C4_ERRORS[:,i]],label_type='center',fontsize=9)
        bottom+=C4_ERRORS[:,i]
    for a,b in zip(x,bottom): ax.text(a,b+.6,f'Total: {int(b)}',ha='center',weight='bold',fontsize=8.5)
    ax.set(xticks=x,xticklabels=SYSTEMS[:2],ylabel='Incorrect fields across three runs',ylim=(0,28),yticks=np.arange(0,26,5)); ax.grid(axis='y')
    legend(ax,2); return fig


def fig9():
    fig,ax=axes((7.0,3.35)); y=np.arange(4)
    for i, s in enumerate(SYSTEMS):
        c = SYSTEM_COLORS[s]
        ax.plot([EQUAL[i], WEIGHTED[i]], [y[i], y[i]], color=c, alpha=.7, lw=1.6)
        ax.scatter(EQUAL[i], y[i], color=c, s=38, zorder=3, marker='o')
        ax.scatter(WEIGHTED[i], y[i], color=c, s=40, zorder=3, marker='s')
        ax.annotate(f'{EQUAL[i]:.2f}%', (EQUAL[i], y[i]), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8)
        ax.annotate(f'{WEIGHTED[i]:.2f}%', (WEIGHTED[i], y[i]), xytext=(0, -11), textcoords='offset points', ha='center', fontsize=8)
    handles = [Line2D([0],[0], marker='o', color='none', markerfacecolor='#666666', markersize=6, label='Equal-case weighting'),
               Line2D([0],[0], marker='s', color='none', markerfacecolor='#666666', markersize=6, label='Field-weighted accuracy')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,1.015), ncol=2, frameon=False)
    ax.set(xlim=(79,100), xticks=np.arange(80,101,5), yticks=y, yticklabels=SYSTEMS, ylim=(3.55,-.55), xlabel='Mean structured accuracy (%)')
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0); ax.grid(axis='x')
    return fig


def fig10():
    fig,ax=axes((7.7,3.3)); data=100*OUTCOMES/OUTCOMES.sum(axis=1,keepdims=True)
    labels=['Case 1 – Trading comparables','Case 2 – Historical credit','Case 3 – Forecasting','Case 4 – Acquisition financing','Case 5 – Covenant assessment']
    left=np.zeros(5); y=np.arange(5)
    for i,label in enumerate(['Correct','Incorrect, but completed','Missing']):
        ax.barh(y,data[:,i],height=.58,left=left,color=COLORS[i],label=label)
        for j,v in enumerate(data[:,i]):
            if v>=4: ax.text(left[j]+v/2,j,f'{v:.1f}%',va='center',ha='center',color='white' if i==0 else 'black',fontsize=8)
            elif v>0: ax.annotate(f'{v:.1f}%',(100,j),xytext=(5,0),textcoords='offset points',ha='left',va='center',fontsize=7.8,annotation_clip=False)
        left+=data[:,i]
    ax.set(yticks=y,yticklabels=labels,xlim=(0,100),xticks=np.arange(0,101,20),xlabel='Share of required structured fields')
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0)); ax.invert_yaxis(); ax.spines['left'].set_visible(False); ax.grid(axis='x'); legend(ax,3); return fig


def fig12():
    """Net change in correct fields across the nine audited S3 executions."""
    labels = ['Case 1 – Runs 1–3', 'Case 2 – Runs 1–3',
              'Case 5 – Run 1', 'Case 5 – Runs 2–3']
    # Colors encode the sign of the change, not the AI architecture.
    fig,ax=plt.subplots(figsize=(7.4,3.25))
    y=np.arange(len(labels))
    colors=['#36846B' if v > 0 else '#B9544D' for v in REVIEW_NET]
    ax.barh(y,REVIEW_NET,height=.56,color=colors,zorder=3)
    ax.set(yticks=y,yticklabels=labels,xlim=(-55,55),
           xticks=np.arange(-50,51,10),xlabel='Net change in correct fields')
    ax.invert_yaxis()
    ax.axvline(0,color='#4B4B4B',linewidth=1,zorder=4)
    ax.grid(axis='x')
    ax.tick_params(axis='y',length=0,pad=9)
    ax.spines['left'].set_visible(False)
    for i,v in enumerate(REVIEW_NET):
        label=f'+{v}' if v > 0 else f'−{abs(v)}'
        ax.annotate(label,(v,i),xytext=(5 if v>0 else -5,0),
                    textcoords='offset points',va='center',
                    ha='left' if v>0 else 'right',fontsize=9,weight='semibold')
    fig.subplots_adjust(left=.29,right=.97,top=.95,bottom=.29)
    fig.text(.29,.095,
             f'All nine audited runs: {REVIEW_TOTAL:+d} fields  |  '
             f'Excluding Case 5 Run 1: {REVIEW_OTHER_RUNS:+d} fields',
             fontsize=8.5,color='#333333')
    return fig


def fig13():
    fig,ax=axes((7,3.6))
    offsets=[(8,7),(8,7),(-8,8),(-8,-13)]
    for i,(x,y) in enumerate(zip(RUNTIME,EQUAL)):
        s = SYSTEMS[i]
        ax.scatter([x],[y],s=46,color=SYSTEM_COLORS[s],zorder=3)
        dx,dy=offsets[i]
        ax.annotate(f'{s}  ({y:.2f}%)',(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',fontsize=8.5)
    ax.set(xlim=(0,500),ylim=(80,98),xticks=np.arange(0,501,100),yticks=np.arange(80,99,3),xlabel='Mean execution time per run (seconds)',ylabel='Equal-case structured accuracy (%)'); ax.grid()
    return fig


def fig14():
    fig,ax=axes((5.0,4.6)); ax.scatter(AUTOMATION[:,0],AUTOMATION[:,1],s=42,color=COLORS[0])
    offsets=[(-8,-13),(-8,8),(8,4),(8,7),(8,4)]
    for i,(x,y) in enumerate(AUTOMATION):
        dx,dy=offsets[i]; ax.annotate(f'Case {i+1} ({x:.2f}, {y:.2f})',(x,y),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',fontsize=8)
    ax.set(xlim=(1,5),ylim=(1,5),xticks=np.arange(1,6),yticks=np.arange(1,6),xlabel='Automation Opportunity Index (1–5)',ylabel='Review Requirement Index (1–5)'); ax.grid(); return fig




def fig6_dotplot():
    fig,ax=axes((6.8,3.2))
    categories=['Part A: Structured accuracy','Part B: Derived accuracy','Part B: Categorical accuracy']
    y=np.arange(len(categories))
    for i,s in enumerate(SYSTEMS):
        vals=C4_ACCURACY[i]
        ax.plot(vals, y + (i-1.5)*0.12, marker='o', ms=5.5, lw=1.2, color=SYSTEM_COLORS[s], label=s)
        for xv, yv in zip(vals, y + (i-1.5)*0.12):
            ax.annotate(f'{xv:.1f}%', (xv, yv), xytext=(5,0), textcoords='offset points', va='center', fontsize=7.8)
    ax.set(yticks=y, yticklabels=categories, xlim=(90,101.5), xticks=np.arange(90,102,2), xlabel='Accuracy (%)')
    ax.grid(axis='x')
    legend(ax,4,'AI configuration')
    return fig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir',type=Path,default=Path(__file__).resolve().parent/'figures')
    p.add_argument('--formats',nargs='+',choices=['png','svg','pdf'],default=['png','svg','pdf'])
    p.add_argument('--dpi',type=int,default=600)
    p.add_argument('--full-scale',action='store_true',help='Retained for compatibility; Figure 6 now uses a zero baseline by default.')
    a=p.parse_args(); a.outdir.mkdir(parents=True,exist_ok=True)
    specs=[
        ('01_architecture',architecture),
        ('02_case1_component_accuracy',lambda:grouped(['Financial inputs\n(n = 30)','Calculations\n(n = 15)','Trading multiples\n(n = 8)','Final valuation\n(n = 6)'],C1_ACCURACY,SYSTEMS,'Correct outputs (%)',(0,112),np.arange(0,101,20),title='AI configuration',size=(7.3,3.4))),
        ('03_case2_run_accuracy',lambda:grouped(['Run 1','Run 2','Run 3'],C2_RUNS,SYSTEMS,'Structured accuracy (%)',(0,112),np.arange(0,101,20),title='AI configuration')),
        ('04_case3_qualitative_heatmap',lambda:heatmap(C3_RUBRIC,C3_LABELS,'Case 3 – Qualitative assessment by criterion','Mean rubric score (0–3)',3,(7,4.25),np.arange(0,3.1,.5))),
        ('05_case4_incorrect_fields',fig5),
        ('06_case4_accuracy',lambda:grouped_by_system(['Part A: Structured accuracy','Part B: Derived accuracy','Part B: Categorical accuracy'],C4_ACCURACY,'Accuracy (%)',(0,103),np.arange(0,101,20),1,size=(7.5,3.25))),
        ('06b_case4_accuracy_dotplot',fig6_dotplot),
        ('07_case5_decision_accuracy',lambda:grouped_by_system(['Structured accuracy','Decision-critical accuracy'],C5_ACCURACY,'Accuracy (%)',(0,110),np.arange(0,101,20),2,size=(7.0,3.25))),
        ('08_case5_qualitative_scores',lambda:grouped_by_system(['Financial analysis quality','Credit memo quality'],C5_QUALITY,'Average qualitative score (out of 30)',(0,34),np.arange(0,31,5),2,suffix='',size=(7.0,3.25))),
        ('09_weighting_sensitivity',fig9),
        ('10_cross_case_output_distribution',fig10),
        ('11_run_variability_heatmap',lambda:heatmap(SD,['Case 1 – Comparables','Case 2 – Historical credit','Case 3 – Forecasting','Case 4 – Acquisition','Case 5 – Covenants'],'Run-to-run variability of structured accuracy','Sample standard deviation (percentage points)',32.33,(7.2,3.8),np.arange(0,31,5),xlabel='AI system configuration')),
        ('12_reviewer_effectiveness',fig12),
        ('13_accuracy_runtime',fig13),('14_automation_review_indices',fig14)]
    for name,fn in specs:
        fig=fn()
        for fmt in a.formats:
            fig.savefig(a.outdir/f'figure_{name}.{fmt}',dpi=a.dpi,bbox_inches='tight',pad_inches=.08)
        plt.close(fig)
        print(f'Created Figure {name[:2]}: {name[3:]}')

if __name__=='__main__':
    main()
