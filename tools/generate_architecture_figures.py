"""Render vector diagrams of the versioned runtime interfaces.

The diagrams contain implementation structure, not empirical performance or
convergence claims. Numerical result plots are retained separately.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'paper/eswa'
INK, BLUE, GREEN, GREY = '#183043', '#e6f0f8', '#eaf4ec', '#f1f3f5'
plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})


def canvas(title, subtitle):
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.set(xlim=(0, 9), ylim=(0, 5.5))
    axis.axis('off')
    axis.text(.25, 5.20, title, fontsize=15, weight='bold', color=INK)
    axis.text(.25, 4.91, subtitle, fontsize=10, color=INK)
    return figure, axis


def box(axis, x, y, width, height, title, body, color=BLUE):
    axis.add_patch(FancyBboxPatch((x, y), width, height,
                   boxstyle='round,pad=0.035,rounding_size=0.07',
                   facecolor=color, edgecolor=INK, linewidth=.9))
    axis.text(x + width/2, y + height - .20, title, ha='center', va='top',
              fontsize=10, weight='bold', color=INK)
    axis.text(x + width/2, y + height/2 - .10, body, ha='center', va='center',
              fontsize=9.5, linespacing=1.35, color=INK)


def arrow(axis, start, end, label=None, dashed=False):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=11,
                                  color=INK, linewidth=1.1,
                                  linestyle='--' if dashed else '-'))
    if label:
        axis.text((start[0]+end[0])/2, (start[1]+end[1])/2 + .08, label,
                  fontsize=8.5, ha='center', color=INK,
                  bbox={'facecolor':'white', 'edgecolor':'none', 'pad':1})


def save(figure, name):
    figure.savefig(OUTPUT / name, format='pdf', bbox_inches='tight', pad_inches=.12,
                   metadata={'CreationDate': None, 'ModDate': None,
                             'Creator': 'tools/generate_architecture_figures.py'})
    plt.close(figure)


def framework():
    fig, ax = canvas('SLIM-SACCCA runtime decision architecture',
                     'Fresh controllers and experience memory for each independent run')
    box(ax, .25, 3.62, 2.3, .98, 'Population state', '12 numerical features\nRaw stagnation counter')
    box(ax, 3.25, 3.62, 2.7, .98, 'Event-triggered LLM', 'Diagnosis and guidance\nShared request-attempt cap')
    box(ax, 6.65, 3.62, 2.05, .98, 'Within-run memory', 'State, action, outcome\nContext retrieval', GREEN)
    arrow(ax, (2.58,4.12), (3.20,4.12))
    arrow(ax, (6.61,4.12), (6.00,4.12))
    box(ax, .25, 2.10, 2.30, 1.02, 'PPO macro policy', '17 inputs; 5 actions\nBuffered policy updates')
    box(ax, 3.25, 2.10, 2.70, 1.02, 'Continuous controller', '12 inputs; 8 parameters\nAC-style head objective')
    box(ax, 6.65, 2.10, 2.05, 1.02, 'Individual DQN', '12 local features\n6 candidate actions')
    arrow(ax, (4.40,3.58), (1.40,3.17))
    arrow(ax, (1.40,3.58), (4.45,3.17))
    ax.text(4.35,3.34,'one-hot guidance',fontsize=8.5,ha='center',color=INK)
    ax.text(1.50,3.40,'numerical state',fontsize=8.5,ha='center',color=INK)
    box(ax, .25, .65, 5.70, .99, 'SACCCA evolutionary executor',
        'Self-learning, cooperation, competition, restart\nSHADE, archive, population reduction, genetic variation', GREEN)
    box(ax, 6.65, .65, 2.05, .99, 'Evaluation record', 'Global FE counter\nMeasured FE trace', GREY)
    for x in (1.40,4.60):
        arrow(ax, (x,2.06), (x,1.69))
    arrow(ax, (7.65,2.06), (5.65,1.69))
    arrow(ax, (6.00,1.14), (6.60,1.14))
    ax.text(.25,.13,'After termination: optional case recording; no feedback to completed fitness.',
             fontsize=10, color=INK)
    save(fig, 'SLIM_SACCCA_Framework.pdf')


def llm_pipeline():
    fig, ax = canvas('LLM diagnosis and request accounting',
                     'Execution definitions; no fixed performance, latency, or parsing claim')
    box(ax, .25, 3.38, 2.55, 1.10, 'State and evidence', 'Population statistics\nHistory and memory\nOptional landscape probes')
    box(ax, 3.25, 3.38, 2.65, 1.10, 'Trigger scheduler', 'Stagnation, diversity\nUnconsumed milestones\nImprovement since diagnosis')
    box(ax, 6.40, 3.38, 2.25, 1.10, 'Admission checks', 'Cooldown / diagnosis cap\n50 attempt slots per run\nRetry slots counted', GREEN)
    arrow(ax,(2.84,3.94),(3.20,3.94))
    arrow(ax,(5.95,3.94),(6.35,3.94))
    box(ax, .25, 1.37, 2.55, 1.20, 'Structured guidance', 'Diagnosis JSON\nOne-hot PPO guidance\nBounded strategy adjustments')
    box(ax, 3.25, 1.37, 2.65, 1.20, 'Provider request', 'Pinned model identifier\nTemperature 0.3\nResponse validation')
    box(ax, 6.40, 1.37, 2.25, 1.20, 'Defined fallback', 'Failure, parse error\nor budget exhaustion\nRule-based response', GREY)
    arrow(ax,(7.51,3.33),(4.63,2.62), 'accepted')
    arrow(ax,(5.95,1.95),(6.35,1.95), 'failure')
    arrow(ax,(3.20,1.95),(2.85,1.95), 'parsed')
    arrow(ax,(7.52,3.33),(7.52,2.62), 'not admitted')
    ax.plot([7.52,7.52,1.53],[1.32,.96,.96],color=INK,linewidth=1.1)
    arrow(ax,(1.53,.96),(1.53,1.32))
    ax.text(.25,.51,'Logs distinguish attempts, successful responses, parsing events, tokens and estimated cost.',
             fontsize=10,color=INK)
    ax.text(.25,.20,'Initial analysis, diagnosis, strategy generation and reporting share the same attempt budget.',
             fontsize=10,color=INK)
    save(fig, 'LLM_Interaction_Architecture.pdf')


def memory():
    fig, ax = canvas('Within-run experience and post-run case recording',
                     'Temporal associations support retrieval; they do not identify causal effects')
    box(ax,.25,3.42,2.50,1.12,'Run-local transition','State and strategy\nBest-fitness gain\nDiversity change')
    box(ax,3.20,3.42,2.65,1.12,'SAKR insertion','Context, action, outcome\nConfidence from raw gain\nTimestamp; decay 0.95',GREEN)
    box(ax,6.32,3.42,2.33,1.12,'Later diagnosis','Top cosine matches\nActions and outcomes\nBounded LLM context')
    arrow(ax,(2.80,3.96),(3.15,3.96))
    arrow(ax,(5.90,3.96),(6.27,3.96))
    box(ax,.25,1.31,2.50,1.17,'Run termination','Freeze final fitness\nPackage trajectory / case\nExport measured records',GREY)
    box(ax,3.20,1.31,2.65,1.17,'Optional case contrast','Requires both successful\nand unsuccessful cases\nNo rule with one case',GREEN)
    box(ax,6.32,1.31,2.33,1.17,'Controlled transfer','Explicit case pooling\nFresh matched controls\nNo automatic prior',GREY)
    arrow(ax,(1.5,3.38),(1.5,2.53),dashed=True)
    arrow(ax,(2.80,1.88),(3.15,1.88))
    arrow(ax,(5.90,1.88),(6.27,1.88),dashed=True)
    ax.text(.25,.46,'The benchmark protocol resets memory and distiller for every run.',fontsize=10,color=INK)
    ax.text(.25,.15,'Post-run rules do not change the fitness already recorded for that run.',fontsize=10,color=INK)
    save(fig, 'Knowledge_Graph_CLSD.pdf')


if __name__ == '__main__':
    framework()
    llm_pipeline()
    memory()
    print('Generated three vector architecture figures.')
