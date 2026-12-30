"""Make orthographic engineering views from the original four project STLs.
Usage: python CAD_Figure.py --cad cad --fonts /path/to/Arial --out output
The STLs use common world coordinates in mm. No remeshing or smoothing.
"""
import argparse
from pathlib import Path
import numpy as np
import trimesh as tm
import shapely as sh
from shapely.geometry import Polygon, LineString
from shapely.ops import polygonize, linemerge
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.patches import PathPatch,FancyArrowPatch
from matplotlib.path import Path as MplPath

def planar_loops(mesh,axis,level):
    """Closed perimeters of coplanar facets. Remove every interior diagonal."""
    ind=np.flatnonzero(np.all(np.abs(mesh.triangles[:,:,axis]-level)<1e-5,axis=1))
    edges=np.sort(mesh.faces[ind][:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    edges,count=np.unique(edges,axis=0,return_counts=True)
    w=np.delete(mesh.vertices[edges[count==1]],axis,axis=2)
    loops={}
    for face in polygonize(sh.linestrings(w)):
        for boundary in [face.exterior,*face.interiors]:
            b=boundary.bounds
            loops[b]=np.array(boundary.coords)[:-1]
    return list(loops.values())

def circles(mesh,axis,level):
    values=[]
    for ring in planar_loops(mesh,axis,level):
        if len(ring)<20:continue
        mid=(ring.max(0)+ring.min(0))/2
        radii=np.linalg.norm(ring-mid,axis=1)
        if np.ptp(radii)<.0002:
            values.append((*mid,2*np.mean(radii)))
    return np.round(sorted(values),5)

def measure(cad):
    m={k:tm.load_mesh(cad/(k+'.stl'),process=True) for k in
       ('tip','arm','electrode_ring','six_channel_mold')}
    assert all(q.is_watertight and q.is_volume for q in m.values())
    tip,arm,ring,mold=m.values()
    floor=mold.facets_origin[np.argmax(np.where(mold.facets_normal[:,2]>.99999,mold.facets_area,0)),2]
    opening=max(planar_loops(mold,2,floor),key=lambda x:Polygon(x).area)
    gel=np.r_[np.ptp(opening,axis=0)[::-1],mold.bounds[1,2]-floor]
    holes=circles(mold,1,mold.bounds[0,1])
    np.testing.assert_allclose(holes,circles(mold,1,mold.bounds[1,1]),atol=.0001)
    shaft=circles(tip,2,tip.bounds[0,2])[0,2]
    base=tip.facets_origin[np.argmax(np.where(tip.facets_normal[:,2]<-.99999,tip.facets_area,0)),2]
    barrel=circles(tip,2,base)
    barrel=barrel[np.isclose(barrel[:,0],0)][0,2]
    tops=np.unique(ring.facets_origin[ring.facets_normal[:,2]>.99999,2])
    pin=circles(ring,2,tops[-2])
    pin=pin[pin[:,2]<2]
    tip_mount=circles(tip,2,tip.bounds[1,2])
    arm_mount=circles(arm,2,arm.bounds[0,2])
    guide=circles(ring,2,ring.bounds[1,2])
    guide=guide[guide[:,2]<5]
    ringID=circles(ring,2,ring.bounds[0,2])
    ringID=ringID[np.isclose(ringID[:,0],0)][0,2]
    print('Cavity L W H',gel,'  mold outer XYZ',mold.extents)
    print('Hole x, height from cavity floor, diameter',holes-[0,floor,0])
    print('Contact holes x,y,d',pin,' Guide holes x,y,d',guide)
    print('Shaft, tangent face, ring ID',barrel,shaft,ringID)
    print('Mount x,y,d: tip',tip_mount,'arm',arm_mount)
    print('Arm lower z, tip top z',arm.bounds[0,2],tip.bounds[1,2])
    return m,holes,gel,barrel,pin,guide,tip_mount,arm_mount,base,shaft

def orthographic(eye):
    z=np.array(eye,dtype=float)
    z/=np.linalg.norm(z)
    x=np.cross([0.,0.,1.],z)
    x/=np.linalg.norm(x)
    return np.array([x,np.cross(z,x),z]).T

class Visible:
    """Exact linear hidden-line clipping in a parallel view.
    Project adjacent-facet silhouette and crease edges only. A triangle can
    obscure an interval where all 3 barycentric weights are nonnegative and
    the triangle lies closer to the eye. Solve these affine tests in t.
    """
    def __init__(self,parts,view):
        self.view=view
        triangles=[]
        self.edges=[]
        ids=[]
        for name,mesh,move in parts:
            v=(mesh.vertices+np.array(move))@view
            front=(mesh.face_normals@view[:,2])>1.e-8
            adj=front[mesh.face_adjacency]
            use=(adj[:,0]^adj[:,1])|(adj.all(1)&(mesh.face_adjacency_angles>np.deg2rad(25)))
            self.edges.append((name,v[mesh.face_adjacency_edges[use]]))
            triangles.append(v[mesh.faces[front]])
            ids.extend([name]*sum(front))
        tri=np.vstack(triangles)
        self.names=np.asarray(ids)
        # Affine fields for barycentric coordinates and depth.
        self.xy=tri[:,:,:2]
        self.tri=tri
        self.bary=np.linalg.inv(np.concatenate([self.xy,np.ones((len(tri),3,1))],axis=2))
        self.depth=(self.bary@tri[:,:,2:]).squeeze(-1)
        self.polys=sh.polygons(self.xy)
        self.tree=sh.STRtree(self.polys)
        self.solid=sh.union_all(self.polys,grid_size=1e-6).simplify(1e-5)
    def fragments(self,segments):
        segments=np.asarray(segments)
        if len(segments)==0:return []
        length=np.linalg.norm(segments[:,1,:2]-segments[:,0,:2],axis=1)
        segments=segments[length>.0001]
        if not len(segments):return []
        lines=sh.linestrings(segments[:,:,:2])
        a,b=self.tree.query(lines,predicate='intersects')
        xy=np.concatenate([segments[a,:,:2],np.ones((len(a),2,1))],axis=2)
        weights=xy@self.bary[b]
        dz=np.einsum('ijk,ik->ij',xy,self.depth[b])-segments[a,:,2]
        tests=np.concatenate([weights+1e-9,(dz-1e-5)[:,:,None]],axis=2)
        base=tests[:,0,:]
        delta=tests[:,1,:]-base
        cut=np.divide(-base,delta,out=np.zeros_like(delta),where=np.abs(delta)>1e-11)
        lower=np.max(np.where(delta>1e-11,cut,0.),axis=1).clip(0.,1.)
        upper=np.min(np.where(delta< -1e-11,cut,1.),axis=1).clip(0.,1.)
        occluded=(upper-lower>1e-7)&~np.any((np.abs(delta)<=1e-11)&(base<0),axis=1)
        hides=[[] for _ in segments]
        for j,l,h in zip(a[occluded],lower[occluded],upper[occluded]):
            hides[j].append((l,h))
        result=[]
        for (start,stop),ranges in zip(segments[:,:,:2],hides):
            d=stop-start
            t=0.
            for lo,hi in sorted(ranges)+[(1.,1.)]:
                if lo>t+1.e-6 and np.linalg.norm((lo-t)*d)>.001:
                    result.append([start+t*d,start+lo*d])
                t=max(t,hi)
        return result
    def contact_fill(self):
        # Use actual depth, so no color is painted onto an obscuring surface.
        patches=[]
        for i in np.flatnonzero(self.names=='contact'):
            piece=self.polys[i]
            q=self.tree.query(piece,predicate='intersects')
            q=q[self.names[q]!='contact']
            if len(q):
                # Contacts and the surrounding solids do not intersect.
                # Depth ordering is constant inside each overlap polygon.
                intersections=sh.intersection(piece,self.polys[q])
                pos=sh.area(intersections)>1.e-10
                if np.any(pos):
                    cross=intersections[pos]
                    loc=sh.get_coordinates(sh.point_on_surface(cross))
                    rel=self.depth[q[pos]]-self.depth[i]
                    cover=(rel[:,:2]*loc).sum(1)+rel[:,2]>1.e-6
                    if np.any(cover):
                        piece=piece.difference(sh.union_all(cross[cover],grid_size=1e-6))
            patches.append(piece)
        return sh.union_all(patches,grid_size=1.e-6).simplify(.002)

def outline_paths(geom):
    for poly in sh.get_parts(geom):
        if poly.geom_type!='Polygon' or poly.area<1e-5:continue
        poly=sh.geometry.polygon.orient(poly,sign=1.)
        for r in (poly.exterior,*poly.interiors):
            pts=np.asarray(r.coords)
            yield MplPath(pts,[MplPath.MOVETO]+[MplPath.LINETO]*(len(pts)-2)+[MplPath.CLOSEPOLY])

def fill(ax,geom,offset,k,color):
    paths=list(outline_paths(geom))
    if not paths:return
    path=MplPath.make_compound_path(*paths)
    path=MplPath(path.vertices*k+offset,path.codes)
    ax.add_patch(PathPatch(path,facecolor=color,edgecolor='none',zorder=2))

def merge(lines):
    if not lines:return []
    all_lines=sh.union_all(sh.linestrings(np.asarray(lines)),grid_size=1e-5)
    geo=sh.line_merge(all_lines)
    return [np.asarray(part.simplify(.008).coords) for part in sh.get_parts(geo) if part.length>.01]

def render(ax,items,eye,center,k,accessories=()):
    view=orthographic(eye)
    vis=Visible(items,view)
    bounds=np.array(vis.solid.bounds).reshape(2,2)
    shift=np.array(center)-bounds.mean(0)*k
    project=lambda pts: (np.asarray(pts)@view)[...,:2]*k+shift
    fill(ax,vis.solid,shift,k,'#f2f2f2')
    if 'contact' in vis.names:
        fill(ax,vis.contact_fill(),shift,k,'#C78217')
    solid=[]
    for name,edges in vis.edges:
        solid.extend(vis.fragments(edges))
    ax.add_collection(LineCollection([p*k+shift for p in merge(solid)],linewidths=.6,
                      colors='black',capstyle='round',joinstyle='round',zorder=4))
    for lines,dashes,weight in accessories:
        bits=vis.fragments(np.asarray(lines)@view)
        if bits:ax.add_collection(LineCollection([p*k+shift for p in merge(bits)],colors='black',
                    linewidths=weight,linestyles=(0,dashes),zorder=3))
    print('panel bounds',bounds*k+shift)
    return project

def box_edges(a,b,view):
    # Only the projected visible edges of the requested purchased-cell envelope.
    edges=[]
    for axis in range(3):
        others=[q for q in range(3) if q!=axis]
        for i in [0,1]:
            for j in [0,1]:
                u,v=others
                if max(view[u]*(2*i-1),view[v]*(2*j-1))<=0:continue
                p=np.array(a,dtype=float)
                p[u]=[a,b][i][u]
                p[v]=[a,b][j][v]
                r=p.copy();r[axis]=b[axis]
                edges.append((p,r))
    return edges

def draw(cad,out,hardware=True):
    m,holes,gel,diam,pins,guides,tmt,amt,base,flat=measure(cad)
    ring=m['electrode_ring'];tip=m['tip'];arm=m['arm'];mold=m['six_channel_mold']
    assert np.allclose(gel,[90,60,35]) and np.isclose(diam,10)
    assert np.allclose(tmt[:,1],amt[:,1])
    assert np.isclose(amt[0,0]-tmt[0,0],40)
    assert np.allclose(circles(tip,2,base)[[0,-1],:2],guides[:,:2])
    assert np.allclose(holes[:,2],4.2) and len(holes)==6
    assert len(pins)==4
    zero=(0,0,0)
    # All printed parts stay in the STL coordinate system. Explosion is Z only.
    tip_z=tip.bounds[1,2]
    arm_z=arm.bounds[0,2]
    def assembly(explode):
        ring_shift=-27*explode;arm_shift=32*explode;cell_shift=16*explode
        parts=[('arm',arm,(0,0,arm_shift)),('tip',tip,zero),('ring',ring,(0,0,ring_shift))]
        if hardware:
            # Purchased inserts are schematic, not STLs. Use the existing project's
            # pin stock diameter. Show ends at the tip plane and above their bosses.
            for x,y,bore in pins:
                assert 1.06<bore
                pin=tm.creation.cylinder(radius=.53,height=17.,sections=64)
                parts.append(('contact',pin,(x,y,ring_shift+8.5)))
        return parts
    def cell(explode,eye):
        # Existing cell envelope from the project CAD (47 by 12 in plan).
        # Height is exactly the measured gap. No cell solid is modeled.
        lower=tip_z+16*explode
        upper=arm_z+16*explode
        cell=box_edges([-3.5,-6,lower],[43.5,6,upper],eye)
        return (cell,(4.,2.25),.6)
    aeye=(-1,-1,1)
    beye=(0,-1,0)
    ceye=(1,-1,1)
    align=[[(x,y,ring.bounds[1,2]-27),(x,y,base)] for x,y,_ in guides]
    align+=[[(x,y,tip_z),(x,y,tip_z+12)] for x,y,_ in tmt]
    align+=[[(x,y,arm_z+16),(x,y,arm_z+32)] for x,y,_ in amt]
    mold_items=[('mold',mold,zero)]
    if hardware:
        # Match the earlier project illustration's six purchased rods, exactly
        # centered on the measured aperture pairs. No edits to the mold.
        for x,z,bore in holes:
            rod=tm.creation.cylinder(radius=2.,height=126.,sections=96)
            rod.apply_transform(tm.transformations.rotation_matrix(np.pi/2,[1,0,0]))
            mold_items.append(('rod',rod,(x,-7.,z)))
    w,h=468,198
    fig=plt.figure(figsize=(w/72,h/72),dpi=150,facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(0,h))
    ax.set_aspect('equal')
    ax.set_axis_off()
    def text(x,y,s,ha='left',bold=False):
        ax.text(x,y,s,fontsize=8,family='Arial',ha=ha,va='center',color='black',
                weight='bold' if bold else 'normal',zorder=8)
    def line(p,q,weight=.45):
        ax.plot(*zip(p,q),color='black',lw=weight,solid_capstyle='butt',zorder=6)
    def call(x,y,txt,where,ha='left'):
        text(x,y,txt,ha)
        line((x+(-2 if ha=='left' else 2),y),where)
    for x,t in zip([4,160,304],'ABC'):text(x,189,t,bold=True)
    a=render(ax,assembly(1),aeye,(86,99),1.29,[cell(1,aeye),(align,(5,4),.4)])
    b=render(ax,assembly(0),beye,(226,108),1.89,[cell(0,beye)])
    c=render(ax,mold_items,ceye,(385,105),1.235)
    text(15,161,'Printer arm')
    line((58,161),a((47,14,90)))
    text(7,127,'Load cell (purchased)')
    line((69,120),a((19,6,52)))
    call(31,66,'Tip',a((-15,7,24)),'right')
    if hardware:
        call(102,36,'Contacts',a((5.5,-5.5,-12.)))
    call(102,12,'Electrode ring',a((8.485,-8.485,-24.0)))
    # Orthographic dimensions. The main diameter is taken at the straight
    # barrel. The bottom face tangent to its roundover is smaller.
    yc=b((0,0,14))[1]
    xl=b((-diam/2,0,0))[0]; xr=b((diam/2,0,0))[0]
    def arrow(uv,xy):
        ax.add_patch(FancyArrowPatch(uv,xy,arrowstyle='-|>',mutation_scale=6.0,
                      lw=.5,shrinkA=0,shrinkB=0,facecolor='black',edgecolor='black',zorder=7))
    arrow(((xl+xr)/2,yc),(xl,yc))
    arrow(((xl+xr)/2,yc),(xr,yc))
    line((xr+3,yc),(xr+13,yc))
    text(xr+15,yc,f'Ø{diam:g} mm')
    left=b((-flat/2,0,0));right=b((flat/2,0,0))
    for x,y in (left,right):
        line((x,y-1.4),(x,23))
    arrow((left[0]-9,26),(left[0],26))
    arrow((right[0]+9,26),(right[0],26))
    line((left[0],26),(right[0],26))
    text((left[0]+right[0])/2,16,f'Ø{flat:g} mm flat','center')
    # The leader touches the opening, not the larger outside of the mold.
    text(310,172,'Gel size')
    text(310,161,' × '.join(f'{x:g}' for x in gel)+' mm')
    line((346,155),c((-30,-15,39)))
    if hardware:
        text(317,21,'Six Ø4 mm rods')
        line((342,28),c((7,-70,10.5)))
    else:
        text(317,21,f'Six Ø{holes[0,2]:g} mm bores')
        line((345,28),c((7,-49,10.5)))
    name='Probe_Assembly' if hardware else 'Probe_STL_Only'
    for ext in ('pdf','png'):
        fig.savefig(out/(name+'.'+ext),dpi=600,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cad',type=Path,default=Path('cad'))
    p.add_argument('--out',type=Path,default=Path('output'))
    p.add_argument('--fonts',type=Path)
    p.add_argument('--stl-only',action='store_true')
    args=p.parse_args()
    if args.fonts:
        for f in args.fonts.iterdir():
            if f.suffix.lower() in ('.ttf','.otf'):fm.fontManager.addfont(str(f))
    for weight in ['normal','bold']:
        face=fm.get_font(fm.findfont(fm.FontProperties(family='Arial',weight=weight),fallback_to_default=False))
        assert face.family_name=='Arial' and ('bold' in face.style_name.lower())==(weight=='bold')
    mpl.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,
                         'pdf.use14corefonts':False,'path.simplify':False})
    args.out.mkdir(exist_ok=True,parents=True)
    draw(args.cad,args.out,not args.stl_only)
