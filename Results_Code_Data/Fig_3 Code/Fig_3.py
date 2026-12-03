import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib import font_manager
import numpy as np
from pathlib import Path

# Typography: use Times New Roman when installed.
try:
    font_manager.findfont('Times New Roman', fallback_to_default=False)
    FONT = 'Times New Roman'
except ValueError:
    FONT = 'Tinos'  # metrically compatible fallback
plt.rcParams.update({'font.family': FONT, 'font.size': 10,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.weight': 'normal',
'mathtext.default': 'regular',})

fig, ax = plt.subplots(figsize=(9, 5.25))
ax.set_aspect('equal'); ax.axis('off')
# Coordinates follow the supplied image (y increases upwards).
pos = {0:(0.89,4.95), 1:(3.73,8.00), 2:(7.58,8.00),
       3:(6.62,5.01), 4:(11.28,5.11), 5:(3.02,2.62),
       6:(5.65,2.62), 7:(5.05,0.75), 8:(8.39,2.62),
       9:(11.18,0.85), 10:(0.74,0.80)}
edges = {(0,1):4.24,(1,2):3.16,(2,4):2.24,(1,3):3.16,
         (2,3):2.83,(3,4):3.00,(0,5):3.16,(5,6):2.24,
         (6,8):2.24,(8,4):3.61,(4,9):3.00,(8,9):2.83,
         (7,8):2.83,(7,9):4.47,(5,7):2.83,(5,10):2.21}
label_pos = {(0,1):(1.45,6.82),(1,2):(5.65,8.70),(2,4):(9.98,7.17),
 (1,3):(4.64,6.48),(2,3):(7.62,6.39),(3,4):(8.81,4.68),
 (0,5):(1.44,3.37),(5,6):(4.36,3.10),(6,8):(7.04,3.10),
 (8,4):(9.65,4.10),(4,9):(11.86,3.12),(8,9):(10.28,2.12),
 (7,8):(7.08,1.28),(7,9):(8.43,0.30),(5,7):(3.54,1.38),
 (5,10):(1.80,1.22)}
GREEN='#087b38'; BLUE='#175da5'; RED='#bd2c25'; EDGE='#666666'
RADIUS=0.35
# Draw underlying network.
for u,v in edges:
    a,b=pos[u],pos[v]
    ax.plot([a[0],b[0]],[a[1],b[1]],color=EDGE,lw=1.0,zorder=1)

def arrow(u,v,color,offset=0,style='-',width=2.0):
    a,b=np.array(pos[u],float),np.array(pos[v],float)
    d=b-a; d=d/np.linalg.norm(d); n=np.array([-d[1],d[0]])
    # Offset parallel paths; trim ends to node boundaries.
    trim=np.sqrt(max(RADIUS**2-offset**2,0))+0.08
    a=a+offset*n+trim*d; b=b+offset*n-trim*d
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,
        shrinkA=0,shrinkB=0,color=color,linewidth=width,linestyle=style,zorder=2))

for u,v in [(0,5),(5,6),(6,8),(8,4)]: arrow(u,v,GREEN)
for u,v in [(4,2),(2,1),(1,0)]: arrow(u,v,BLUE,offset=0.15)
for u,v in [(0,1),(1,2),(2,4)]: arrow(u,v,RED,offset=0.15,style=(0,(5,4)))

for i,(x,y) in pos.items():
    ax.add_patch(Circle((x,y),RADIUS,facecolor={0:'#9bd5ef',4:'#f69a9d'}.get(i,'white'),
        edgecolor='black',linewidth=1.3,zorder=3))
    ax.text(x,y,str(i),ha='center',va='center',fontweight='normal',zorder=4)
for e,w in edges.items():
    ax.text(*label_pos[e],f'{w:.2f}',ha='center',va='center',fontweight='normal')

# Legend box: change x0, y0 to move all legend contents together.
x0,y0=11.98,5.85
box_w,box_h=3.68,3.18
ax.add_patch(Rectangle((x0,y0),box_w,box_h,facecolor='white',edgecolor='#888888',lw=0.8))
for dy,color,style,label in [(2.70,GREEN,'-',r'Selected forward $P_b$'),
    (2.02,BLUE,'-',r'Selected return $P_r$'),
    (1.34,RED,(0,(5,4)),r'Alternative forward $P_a$')]:
    y=y0+dy
    ax.add_patch(FancyArrowPatch((x0+.25,y),(x0+.90,y),arrowstyle='-|>',
        mutation_scale=12,linewidth=2,color=color,linestyle=style,shrinkA=0,shrinkB=0))
    ax.text(x0+1.05,y,label,va='center')
ax.text(x0+.25,y0+.70,r'$s=0,\quad t=4$',va='center')
ax.text(x0+.25,y0+.30,r'$L_{\max}=21$',va='center')

ax.set_xlim(0.30,15.75); ax.set_ylim(0.12,9.12)
fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
for ext in ['png','svg','eps','pdf']:
    fig.savefig(Path(__file__).with_name(f'fig3_graph.{ext}'),dpi=600,
        bbox_inches='tight',pad_inches=0.02,facecolor='white')
plt.show()
