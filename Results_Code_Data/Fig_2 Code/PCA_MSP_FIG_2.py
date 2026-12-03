import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D
import numpy as np

plt.rcParams.update({'font.family':'serif','font.size':12,'mathtext.fontset':'stix','svg.fonttype':'none'})
fig = plt.figure(figsize=(7, 8))

gs = fig.add_gridspec(
    2, 1,
    height_ratios=[1.4, 0.8],
    hspace=0.03
)
ax = fig.add_subplot(gs[0])
ax_table = fig.add_subplot(gs[1])

ax.set_aspect('equal'); ax.axis('off')
pos={0:(0,0),1:(2.3,1.6),2:(2.3,-1.6),3:(4.7,0),4:(7.2,0)}
edges={(0,1):(2,2),(0,2):(3,3),(1,3):(2,10),(2,3):(2,2),(3,4):(2,2),(1,4):(6,6),(2,4):(6,6)}
blue='#0069b4'; red='#d71920'; grey = '#000000'; #grey='#858d98'

def edge(u,v,color=grey,style='-',rad=0,offset=0,arrow=False,width=1.5):
    a,b=np.array(pos[u],float),np.array(pos[v],float)
    d=b-a; n=np.array([-d[1],d[0]])/np.linalg.norm(d)
    a+=offset*n; b+=offset*n
    p=FancyArrowPatch(a,b,connectionstyle=f'arc3,rad={rad}',arrowstyle='-|>' if arrow else '-',mutation_scale=17,shrinkA=16,shrinkB=16,linewidth=width,color=color,linestyle=style,zorder=2 if arrow else 1)
    ax.add_patch(p)

for u,v in edges:
    edge(u,v,rad=-.40 if (u,v)==(1,4) else .40 if (u,v)==(2,4) else 0)
for u,v in [(0,2),(2,3),(3,4)]: edge(u,v,blue,offset=.11,arrow=True,width=2)
for u,v in [(0,1),(1,3),(3,4)]: edge(u,v,red,'--',offset=-.11,arrow=True,width=2)
for i,(x,y) in pos.items():
    ax.add_patch(Circle((x,y),.26,facecolor={0:'#a9d9f5',4:'#f6b6bd'}.get(i,'white'),edgecolor='black',linewidth=1.8,zorder=4))
    ax.text(x,y,str(i),ha='center',va='center',fontsize=17,fontweight='bold',zorder=5)
label_pos = {
    (0,1): (0.85, 1.0),
    (0,2): (0.85, -1.12),
    (1,3): (3.65, 1.12),
    (2,3): (3.65, -1.25),
    (3,4): (5.95, -0.48),
    (1,4): (5.0, 2.15),
    (2,4): (5.0, -2.15)
}
for e,c in edges.items(): ax.text(*label_pos[e],f'({c[0]}, {c[1]})',ha='center',va='center',fontsize=13)
ax.legend(handles=[Line2D([0],[0],color=blue,lw=3,label='Selected path 0 → 2 → 3 → 4'),Line2D([0],[0],color=red,lw=3,ls='--',label='Shorter physical path 0 → 1 → 3 → 4'),Line2D([0],[0],color=grey,lw=2,label='Network edge')],loc='upper left',frameon=False,bbox_to_anchor=(-0.12, 0.995))
ax.text(7.2,1.35,'$s=0,\\ t=4$\n$B=7,\\ h_s=0$',ha='center',va='center',bbox=dict(boxstyle='round,pad=.45',fc='#f5f6f8',ec='#555b66'))
ax.text(3.6,-2.65,r'Edge labels: $(c_p,c_s)$; penalized edge $(1,3)$ shown in red.',ha='center')
# ax.set_xlim(-.55,8.15); ax.set_ylim(-3.45,3.65)
ax.set_xlim(-0.35, 7.50)
ax.set_ylim(-3.05, 2.95)
# ax.set_xlim(-0.28, 7.85)
# ax.set_ylim(-3.15, 3.35)

# ==================================================
# TABLE BELOW THE GRAPH
# ==================================================

ax_table.axis('off')

headers = [
    'Step',
    'Expanded label',
    'Generated labels / Decision'
]

table_data = [
    [
        '1',
        r'$L_0=(0,\,0,\,0,\,[0])$',
        r'$L_1=(1,\,2,\,2,\,[0,1])$ — $\mathbf{retained}$'
        '\n'
        r'$L_2=(2,\,3,\,3,\,[0,2])$ — $\mathbf{retained}$'
    ],
    [
        '2',
        r'$L_1=(1,\,2,\,2,\,[0,1])$',
        r'$L_{3a}=(3,\,4,\,12,\,[0,1,3])$ — $\mathbf{retained}$'
        '\n'
        r'$(4,\,8,\,8,\,[0,1,4])$ — $\mathbf{pruned}$ $(8>B)$'
    ],
    [
        '3',
        r'$L_2=(2,\,3,\,3,\,[0,2])$',
        r'$L_{3b}=(3,\,5,\,5,\,[0,2,3])$ — $\mathbf{retained}$'
        '\n'
        r'$(4,\,9,\,9,\,[0,2,4])$ — $\mathbf{pruned}$ $(9>B)$'
    ],
    [
        '4',
        r'$L_{3b}=(3,\,5,\,5,\,[0,2,3])$',
        r'$L_4=(4,\,7,\,7,\,[0,2,3,4])$'
        r' — $\mathbf{retained}$;'
        '\n'
        r'feasible target label'
    ],
    [
        '5',
        r'$L_4=(4,\,7,\,7,\,[0,2,3,4])$',
        r'Target reached; return $P=[0,2,3,4]$'
    ]
]

# Create the table
# table = ax_table.table(
#     cellText=table_data,
#     colLabels=headers,
#     cellLoc='center',
#     colLoc='center',
#     colWidths=[0.10, 0.32, 0.58],
#     # colWidths=[0.01, 0.14, 0.10],
#     #bbox=[0, 0, 1, 1]
#     bbox=[0, 0.20, 1, 0.80]
# )
table = ax_table.table(
    cellText=table_data,
    colLabels=headers,
    cellLoc='center',
    colLoc='center',
    loc='upper center'
)

# Font settings
table.auto_set_font_size(False)
table.set_fontsize(13)

# Relative row heights
row_heights = [0.10, 0.16, 0.16, 0.16, 0.16, 0.10]

# Format individual cells
table.auto_set_font_size(False)
table.set_fontsize(10)
table.auto_set_column_width(col=[0, 1, 2])
for (row, col), cell in table.get_celld().items():

    cell.set_edgecolor('black')
    cell.set_linewidth(1.0)
    cell.set_facecolor('white')
    cell.set_height(row_heights[row])
    if col == 0:
        cell.PAD = 0.20

    # Font settings for all table cells
    cell.set_text_props(
        fontfamily='Times New Roman',
        fontsize=10,
        fontweight='bold',
        color='black'
    )

    # Header formatting
    if row == 0:
        cell.set_linewidth(1.3)

    # Left-align the decision column
    if row > 0 and col == 2:
        cell.set_text_props(ha='left')

table.auto_set_column_width(col=[0, 1, 2])

# ==================================================
# FIGURE LAYOUT AND EXPORT
# ==================================================
fig.tight_layout(pad=0)

fig.subplots_adjust(
    left=0.01,
    right=0.99,
    top=0.99,
    bottom=0.01,
    hspace=0.03
)

# for ext in ['png', 'svg', 'eps', 'pdf']:

#     fig.savefig(
#         f'pca_msp_combined.{ext}',
#         dpi=600,
#         bbox_inches='tight',
#         pad_inches=0.02,
#         facecolor='white'
#     )
from matplotlib.text import Text

for text in ax.findobj(match=Text):
    text.set_fontfamily('Times New Roman')
    text.set_fontsize(10)
    text.set_color('black')


# Subfigure label below the graph
ax.text(
    0.5, 0.04, '(a)',
    transform=ax.transAxes,
    ha='center',
    va='top',
    fontfamily='Times New Roman',
    fontsize=10,
    fontweight='normal'
)

#Subfigure label below the table
ax_table.text(
    0.5, 0.09, '(b)',
    transform=ax_table.transAxes,
    ha='center',
    va='top',
    fontfamily='Times New Roman',
    fontsize=10,
    fontweight='normal'
)

plt.savefig("Fig2.svg", dpi=600,bbox_inches="tight")
plt.savefig("Fig2.png", dpi=600, bbox_inches="tight")
plt.savefig("Fig2.eps", dpi=600, format="eps", bbox_inches="tight")

plt.show()
