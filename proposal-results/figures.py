"""Rebuild both figures with Python 3 and Matplotlib.

Run: python figures.py [output-directory] [--fonts DIRECTORY]
Requires Arial Regular and Bold installed locally, or supply the directory
containing the licensed TrueType files. No data download or image input.
"""
from pathlib import Path
import argparse
import math
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle, FancyArrowPatch
from matplotlib.ticker import FormatStrFormatter

# Data supplied by the authors. Each tuple is (pressure in mmHg, force in N,
# impedance drop in percent). Only adjacent rows in a series are connected.
DATA = {
    4:  [(0, .150, 2.00), (1.67, .151, 2.73), (3.33, .151, 3.49), (5, .151, 4.25)],
    6:  [(0, .213, 1.73), (2.5, .214, 2.46), (5, .214, 3.26), (7.5, .215, 4.08)],
    8:  [(0, .273, 1.49), (3.33, .275, 2.26), (6.67, .276, 3.09), (10, .277, 3.95)],
    10: [(0, .333, 1.34), (4.17, .335, 2.11), (8.33, .336, 2.95), (12.5, .338, 3.85)],
    12: [(0, .392, 1.21), (5, .395, 1.99), (10, .396, 2.84), (15, .398, 3.77)],
}
# Okabe–Ito colors, with redundant symbol coding.
STYLES = [('#0072B2','o'),('#D55E00','s'),('#009E73','^'),('#CC79A7','D'),('#000000','v')]
WIDTH = 6.5
DPI = 600

def configure(font_dir):
    if font_dir:
        for f in Path(font_dir).rglob('*'):
            if f.suffix.lower() in ('.ttf','.otf'):
                fm.fontManager.addfont(str(f))
    for weight in ('normal','bold'):
        face = fm.FontProperties(family='Arial', weight=weight)
        path = fm.findfont(face, fallback_to_default=False)
        font = fm.get_font(path)
        if font.family_name != 'Arial' or ('bold' in font.style_name.lower()) != (weight=='bold'):
            raise RuntimeError('Arial Regular and Bold are required.')
    mpl.rcdefaults()
    mpl.rcParams.update({
        'font.family':'Arial','font.size':8,'axes.labelsize':8,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
        'axes.linewidth':.8,'axes.spines.right':False,'axes.spines.top':False,
        'axes.grid':False,'axes.facecolor':'white','figure.facecolor':'white',
        'savefig.facecolor':'white','savefig.transparent':False,
        'pdf.fonttype':42, 'pdf.use14corefonts':False, 'path.simplify':False,
        'lines.solid_capstyle':'butt','lines.solid_joinstyle':'miter',
    })

def export(fig,out,name):
    fig.canvas.draw()
    for suffix in ['pdf','png']:
        fig.savefig(out/(name+'.'+suffix), dpi=DPI, bbox_inches=None,
                    facecolor='white',transparent=False)
    plt.close(fig)

def curves(out):
    fig=plt.figure(figsize=(WIDTH,2.80),dpi=150)
    axes=[fig.add_axes([x,.174,.367,.655]) for x in (.093,.595)]
    for k,ax in enumerate(axes):
        for (stiff,rows),(color,marker) in zip(DATA.items(),STYLES):
            pressure=[r[0] for r in rows]
            response=[r[k+1] for r in rows]
            line,=ax.plot(pressure,response,color=color,linewidth=.95,
                          marker=marker,markersize=2.8 if marker=='D' else 3.25,markeredgecolor=color,
                          markeredgewidth=.30,markerfacecolor=color,
                          label=f'{stiff} kPa')
            assert list(zip(line.get_xdata(),line.get_ydata()))==list(zip(pressure,response))
        ax.set_xlim(-.48,15.45)
        ax.set_xticks([0,5,10,15])
        ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.tick_params(width=.8,length=3,direction='out',pad=3)
        ax.set_xlabel('Channel pressure (mmHg)',labelpad=5)
        ax.set_ylabel(('Force (N)','Impedance drop (%)')[k],labelpad=5)
        if k==0:
            ax.set_ylim(0,.45)
            ax.set_yticks([0,.1,.2,.3,.4])
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        else:
            ax.set_ylim(0,5)
            ax.set_yticks([0,1,2,3,4,5])
            ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
        fig.text([.018,.520][k],.857,'AB'[k],weight='bold',fontsize=8,
                 ha='left',va='center')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.985),
               title='Gel stiffness',title_fontsize=8,borderpad=.12,labelspacing=.35,
               ncol=5,frameon=False,borderaxespad=0,handlelength=2.1,
               columnspacing=1.9,handletextpad=.55)
    export(fig,out,'Pressure_Response')

def section(out):
    # Gel coordinates are in mm. Positive depth is downward.
    # Only the tip width, contact centers, channel geometry and gel dimensions
    # are specified. The latex is a symbolic double contour; the tip is
    # truncated. Contact symbol size does not indicate electrode diameter.
    x0,x1=-44,66
    y0,y1=-19,44
    fig=plt.figure(figsize=(WIDTH,WIDTH*(y1-y0)/(x1-x0)),dpi=150)
    ax=fig.add_axes([0,0,1,1],xlim=(x0,x1),ylim=(y1,y0))
    ax.set_aspect('equal',adjustable='box')
    ax.axis('off')
    black='#000000'
    gel='#F4E8D6'
    fluid='#A9D8ED'
    connection='#237DA7'
    def txt(x,y,text,**kw):
        return ax.text(x,y,text,ha=kw.pop('ha','center'),va='center',
                       fontsize=8,color=black,zorder=9,**kw)
    def seg(x,y,X,Y,lw=.5,c=black,z=4,**kw):
        return ax.plot([x,X],[y,Y],linewidth=lw,color=c,zorder=z,**kw)[0]
    def dim(start,end,style='<|-|>'):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,lw=.52,
                     mutation_scale=6.5,color=black,shrinkA=0,shrinkB=0,zorder=6))
    def rect(x,y,w,h,fc='white',lw=.65,z=2):
        shape=Rectangle((x,y),w,h,facecolor=fc,edgecolor=black,linewidth=lw,zorder=z)
        ax.add_patch(shape)
        return shape
    body=rect(-30,0,60,35,gel)
    # Show the wrapping outside the gel except at the tip and contact locations.
    ax.plot([-6.15,-30.42,-30.42,30.42,30.42,6.15],
            [-.42,-.42,35.42,35.42,-.42,-.42],lw=.45,color=black,zorder=3)
    centers=[(-14,6.5),(-7,6.5),(7,6.5),(14,6.5),(-4,14),(4,14)]
    channels=[]
    for xy in centers:
        circle=Circle(xy,2,facecolor=fluid,edgecolor=black,linewidth=.65,zorder=5)
        channels.append(circle)
        ax.add_patch(circle)
    # Draw the tip with the lower face at depth zero.
    tip=rect(-5,-9,10,9)
    txt(0,-4.6,'Flat tip')
    # Width is measured across the tip. The load cell is schematic.
    rect(-5,-12.7,10,3.7)
    txt(0,-10.85,'Load cell')
    for x in (-5,5):
        seg(x,-13.05,x,-15.5,lw=.38)
    dim((-5,-14.85),(5,-14.85))
    txt(0,-17,'10 mm')
    dim((8,-12.7),(8,-2.35),'-|>')
    txt(9.25,-10.85,'2.5 mm press',ha='left')
    # Enlarge the contact symbols vertically. Each touches the surface and
    # retains its specified x coordinate without extending into the tip.
    for x in (-5.5,5.5):
        ax.add_patch(Ellipse((x,-.69),.55,1.38,edgecolor='none',
                            facecolor=black,zorder=8))
    txt(-21,-11.2,'Four contacts (two shown),')
    txt(-21,-8.5,'x = ±5.5 mm')
    seg(-14.7,-7.55,-5.5,-.84)
    txt(23,-6.8,'Latex layer')
    seg(23,-5.45,25,-.42)
    # Dimension extension lines terminate at the geometry they measure.
    for x in (-30,30):
        seg(x,36.1,x,40.2,.38)
    dim((-30,39),(30,39))
    txt(0,41.4,'60 mm')
    for y in (0,35):
        seg(-31,y,-36.5,y,.38)
    dim((-35.35,0),(-35.35,35))
    txt(-37.9,17.5,'35 mm',rotation=90)
    # Depth arrows to the two rows of centers.
    dim((-19.3,0),(-19.3,6.5))
    seg(-20.1,6.5,-16.0,6.5,.4,ls=(0,(2.7,2)))
    txt(-24.25,3.25,'6.5 mm')
    # The lower row dimension is centered in the gap between the bores.
    # Interrupt the stem around the text and stop the guide at the near rim.
    dim((0,5.35),(0,0),'-|>')
    dim((0,8.65),(0,14),'-|>')
    txt(0,7,'14 mm')
    seg(0,14,2,14,.4,ls=(0,(2.2,1.45)))
    txt(-22.1,14.6,'Six channels,')
    txt(-22.1,17.15,'Ø4 mm')
    seg(-18.8,13.15,-15.18,8.115)
    txt(-20,25,'Gel')
    txt(0,31.1,'Channels run into the page; connections shown schematically.')
    # Branch lines denote connections outside the drawing plane, independent
    # of both the dimension guides and the unspecified tube length and bore.
    xb=49
    half=.58
    # The open neck, water level, outlet and tube share a continuous outline.
    waterline=-8.3
    bottom=-1.6
    tube_y=20
    wall=[(xb-3,-15),(xb-3,-12.4),(xb-7,-9.7),
          (xb-7,bottom),(xb-half,bottom),(xb-half,tube_y-half),
          (30.42,tube_y-half)]
    other=[(xb+3,-15),(xb+3,-12.4),(xb+7,-9.7),
           (xb+7,bottom),(xb+half,bottom),(xb+half,tube_y+half),
           (30.42,tube_y+half)]
    ax.add_patch(Polygon([(xb-7,waterline),*wall[3:],*other[3:][::-1],(xb+7,waterline)],
                         closed=True,facecolor=fluid,edgecolor='none',zorder=2))
    for edge in (wall,other):
        ax.plot(*zip(*edge),lw=.58,color=black,zorder=4)
    seg(xb-7,waterline,xb+7,waterline,.48)
    # One distinct blue path per channel. All run under the label layer.
    bends={-14:26.65,-7:23.5,-4:21.1,4:18.6,7:16.95,14:15.95}
    # Keep the six paths separate even at the outlet. They are ordered
    # left to right, from the bottom to the top of the tube opening.
    for i,(x,depth) in enumerate(sorted(centers)):
        start_y=tube_y+half*(5-2*i)/6
        ax.plot([30.42,x,x],[start_y,bends[x],depth+2],
                color=connection,lw=.50,zorder=3.5)
    # Reference the center of the 14 mm row, not the tube junction.
    hx=34
    seg(hx-.7,waterline,xb-7.45,waterline,.4)
    seg(30.95,14,hx+.7,14,.4)
    dim((hx,14),(hx,waterline))
    txt(37,2.85,'Height sets pressure',rotation=90)
    txt(39.4,2.85,'(not to scale)',rotation=90)
    txt(xb,-4.95,'Water')
    txt(56,7,'Tube')
    seg(53.3,7,xb+half,5.5)
    txt(xb,23.15,'Tube and bottle')
    txt(xb,25.8,'not to scale')
    bar=seg(xb-5,32,xb+5,32,lw=1.6)
    txt(xb,29.6,'10 mm')
    fig.canvas.draw()
    # Numeric checks on model coordinates and rendered scale.
    assert (body.get_width(),body.get_height())==(60,35)
    assert tip.get_width()==10 and tip.get_y()+tip.get_height()==0
    assert [(c.center,c.radius) for c in channels]==[(xy,2) for xy in centers]
    assert bar.get_xdata()[1]-bar.get_xdata()[0]==10
    xy=ax.transData.transform
    assert math.isclose(math.dist(xy((0,0)),xy((10,0))),
                        math.dist(xy((0,0)),xy((0,10))),rel_tol=1e-10)
    export(fig,out,'Gel_Cross_Section')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path,nargs='?',default=Path('output'))
    ap.add_argument('--fonts',type=Path)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    configure(args.fonts)
    curves(args.output)
    section(args.output)
