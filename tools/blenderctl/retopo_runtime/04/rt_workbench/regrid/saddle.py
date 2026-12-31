"""Cross-cut cylindrical seats, in millimetres. Coordinates come from the input seams.

The long cylinder has a horizontal circular directrix. Its ends are trimmed by
transverse open cylinders. End contours and trim paths are shared by construction.
All indices passed to solve refer to the input triangle array.
"""
from math import acos, ceil, pi
import numpy as np
from .source import need


def _edges(faces):
    e = {(a,b) for face in faces.tolist() for a,b in zip(face,face[1:]+face[:1])}
    return {tuple(sorted((a,b))) for a,b in e if (b,a) not in e}


def _chain(edges, start=None):
    links = {}
    for a,b in edges:
        links.setdefault(a,[]).append(b)
        links.setdefault(b,[]).append(a)
    ends = sorted(a for a,row in links.items() if len(row)==1)
    need(len(ends)==2 and all(len(row)<=2 for row in links.values()), 'expected an open rail')
    if start is None:
        start = ends[0]
    need(start in ends, 'inconsistent rail junction')
    path = [start]
    last = None
    for a in path:
        path.extend(x for x in links[a] if x!=last)
        last = a
    need(len(path)==len(edges)+1, 'broken rail')
    return path


def _circle(xy):
    mean = xy.mean(0)
    u = xy-mean
    par = np.linalg.lstsq(np.c_[2*u,np.ones(len(u))],np.sum(u*u,axis=1),rcond=None)[0]
    center = mean+par[:2]
    r = np.linalg.norm(xy-center,axis=1)
    need(np.ptp(r)<.001, 'non-circular guide')
    return center,float(r.mean())


def _pitch(r,tol,offset):
    # Maximum chord length measured along the circular arc, including outward slack.
    need(0 < tol < r, 'invalid fitting tolerance')
    return 2*acos((r-tol)/(r+offset))*r


def _count(length,pitch,odd):
    n = max(1,ceil(length/pitch))
    return n+(n%2!=odd)


def _shape(xyz,quads,axes):
    a = xyz[quads] @ axes
    d = np.roll(a,-1,axis=1)-a
    z = np.roll(d,1,axis=1)
    turn = z[:,:,0]*d[:,:,1]-d[:,:,0]*z[:,:,1]
    l = np.linalg.norm(d,axis=2)
    return turn,l


def _transition(arc,back,axes,project=None):
    """Send an odd run of trim edges into each opposing edge.

    The inner chain is a rounded offset of that edge. Its even-sided cap is
    peeled from the two ends, keeping the exposed trim vertices at valence 3.
    Dynamic programming selects run lengths and the depth of each inward curve.
    """
    n, m = len(arc)-1, len(back)-1
    need(n>=m>=1 and (n-m)%2==0, 'trim parity')
    # Use a common orientation for all candidate sectors.
    polygon = np.vstack((arc,back[::-1])) @ axes
    sign = np.sign((polygon[:,0]*np.roll(polygon[:,1],-1) -
                    polygon[:,1]*np.roll(polygon[:,0],-1)).sum())
    states = {0:(0.,[])}
    for j,(a,b) in enumerate(zip(back,back[1:])):
        nxt = {}
        for i,(cost,plan) in states.items():
            for stop in range(i+1,n-(m-j-1)+1,2):
                if j==m-1 and stop!=n:
                    continue
                k = stop-i
                top = arc[i:stop+1]
                t = np.arange(k+1)[:,None]/k
                chord = a+t*(b-a)
                # Local indices: first the exposed trim, then its matching inward rail.
                base = k+1
                faces = [(h,h+1,base+h+1,base+h) for h in range(k)]
                faces += [(base+h,base+h+1,base+k-h-1,base+k-h) for h in range(k//2)]
                faces = np.asarray(faces)
                for depth in ((.0,) if k==1 else (.18,.30,.42)):
                    inner = chord+(top-chord)*(4*depth*t*(1-t))
                    if project is not None and k>1:
                        inner[1:-1] = project(inner[1:-1])
                    inner[0],inner[-1] = a,b
                    xyz = np.vstack((top,inner))
                    turn,l = _shape(xyz,faces,axes)
                    if (turn*sign<=1.e-9).any():
                        continue
                    sine = turn*sign/l/np.roll(l,1,axis=1)
                    penalty = np.sum(l.max(1)/l.min(1) + 1/sine.min(1))
                    if project is not None:
                        # Limit diagonal sweep across the cylinder as well as quad warp.
                        x = xyz[faces]
                        width = np.linalg.norm(x[:,:,:2]-np.roll(x[:,:,:2],2,axis=1),axis=2).max()
                        penalty += 8*width**2
                    val = cost+penalty
                    if stop not in nxt or val<nxt[stop][0]:
                        nxt[stop] = val,plan+[(i,stop,inner,faces)]
        states = nxt
    need(n in states, 'no convex odd-run transition')
    out = [*arc,*back]
    faces = []
    for j,(i,stop,inner,q) in enumerate(states[n][1]):
        ids = [*range(i,stop+1),n+1+j,*range(len(out),len(out)+len(inner)-2),n+2+j]
        out.extend(inner[1:-1])
        faces.extend(np.asarray(ids)[q])
    return np.asarray(out),np.asarray(faces)


def _seat(v,slot,waist,cap,center,r,tol):
    near = slot & cap
    cut = slot & waist
    junction = {i for e in near for i in e} & {i for e in cut for i in e}
    need(len(junction)==1, 'nonunique seat-plane contact')
    joint = next(iter(junction))
    lip = _chain(near,joint)[::-1]
    seam = _chain(cut,joint)
    rim = _chain(slot-near-cut,lip[0])[1:-1]
    end = _chain(cap-near,lip[0])[1:-1]
    # Local plane basis: across the lip and along the cylinder axis.
    x = v[seam[-1]]-v[lip[0]]
    x[2] = 0
    across = np.cross(v[rim[0]]-v[lip[0]], [0.,0.,1.])
    across = across*np.sign(across@x)/np.linalg.norm(across)
    axis = np.cross([0.,0.,1.],across)
    axis *= np.sign(axis@(v[rim[0]]-v[lip[0]]))
    axes = np.array([across,[0.,0.,1.]]).T
    c,radius = _circle(v[rim] @ axes)
    delta = c-v[joint] @ axes
    split = np.arctan2(delta[1],delta[0])
    need(0 < split < pi, 'unsupported axial trim')
    bias = tol*.225
    pitch = _pitch(radius,tol,bias)
    outer = _count(split*radius,pitch,(len(end)-1)%2)
    inner = _count((pi-split)*radius,pitch,outer%2)
    need(inner>=3, 'short saddle seam')
    # Slightly shorten the anchored intervals: there is no slack at the shoulders.
    tail = .945*(pi-split)/inner
    theta = np.r_[np.linspace(0,split,outer+1),np.linspace(split+tail,pi-tail,inner-1),pi]
    direction = np.c_[np.cos(theta),np.sin(theta)]
    radii = np.full(len(theta),radius+bias)
    back = (c-direction*radii[:,None]) @ axes.T + axis*(v[rim[0]]@axis)
    back[[0,-1]] = v[[rim[0],rim[-1]]]
    radii[outer+1:-1] = radius+.35*tol
    front = (c-direction*radii[:,None]) @ axes.T + axis*(v[lip[0]]@axis)
    # Intersect every shared generator with the horizontal circular directrix.
    dx = front[outer:,:2] @ across[:2] - center @ across[:2]
    side = np.sign((v[joint,:2]-center) @ axis[:2])
    radicand = r*r-dx*dx
    need(np.all(radicand>0), 'missing intersection with waist')
    front[outer:,:2] = center + dx[:,None]*across[:2] + side*np.sqrt(radicand)[:,None]*axis[:2]
    front[[0,outer,-1]] = v[[lip[0],joint,seam[-1]]]
    n = len(theta)
    i = np.arange(n-1)
    surface = np.vstack((front,back)),np.c_[i,i+1,i+n+1,i+n]
    plane = _transition(front[:outer+1],v[end],axes)
    return surface,plane,front[outer:]


def _weld(parts):
    coords,faces,seen = [],[],{}
    for points,quads in parts:
        ids = []
        for point in points:
            i = seen.setdefault(tuple(point),len(coords))
            if i==len(coords):
                coords.append(point)
            ids.append(i)
        faces.extend(np.asarray(ids)[quads])
    return np.asarray(coords),np.asarray(faces)


def _orient(part,source):
    xyz,q = part
    face = xyz[q[0]]
    # Compare locally; curved patches can turn through a half-circle.
    tri = source[np.argmin(np.linalg.norm(source.mean(1)-face.mean(0),axis=1))]
    if np.cross(face[1]-face[0],face[-1]-face[0]) @ np.cross(tri[1]-tri[0],tri[2]-tri[0]) < 0:
        q = q[:,::-1]
    return xyz,q


def solve(v,f,patches):
    """Rebuild two transverse seats, their common vertical waist and both end caps.

    Inputs: triangle-index groups [seat A, waist, seat B, cap A, cap B].
    Output: five (xyz,quads) pairs in that order. Shared endpoints are exact.
    """
    tol = .01
    v,f = np.asarray(v,dtype=float),np.asarray(f)
    a,wall,b,left,right = [_edges(f[list(ids)]) for ids in patches]
    free = wall-a-b-left-right
    base = {e for e in free if set(e)&{i for edge in (left|right)&wall for i in edge}}
    need(base, 'no waist base')
    while True:
        endpoints = {x for e in base for x in e}
        more = {e for e in free-base if set(e)&endpoints}
        if not more:
            break
        base |= more
    def rail(edges,adjacent):
        start, = {i for e in edges for i in e} & {i for e in adjacent for i in e}
        return v[_chain(edges,start)]
    bottom = rail(base,wall & left)
    top = rail(free-base,wall & a)
    need(np.ptp(bottom[:,2])<.0001 and np.ptp(top[:,2])<.0001,'inclined waist')
    center,r = _circle(np.vstack((bottom[:,:2],top[:,:2])))
    seat_a,cap_a,arc_a = _seat(v,a,wall,left,center,r,tol)
    seat_b,cap_b,arc_b = _seat(v,b,wall,right,center,r,tol)
    ex = (bottom[0,:2]-center)/np.linalg.norm(bottom[0,:2]-center)
    ey = np.array([-ex[1],ex[0]])
    ey *= np.sign((bottom[1,:2]-center) @ ey)
    def phase(point):
        delta = point[:2]-center
        return np.arctan2(delta@ey,delta@ex)*r
    low,high,total = phase(top[0]),phase(top[-1]),phase(bottom[-1])
    need(0<low<high<total,'overlapping or wrapped waist guides')
    bias = tol*.215
    pitch = _pitch(r,tol*.95,bias)
    shoulder = min(.8*(high-low)/(len(top)-1),pitch*.65)
    lo,hi = low+shoulder,high-shoulder
    count = _count(hi-lo,pitch,True)
    reach_a = _count(lo,pitch,len(arc_a)%2)
    reach_b = _count(total-hi,pitch,len(arc_b)%2)
    need(reach_a%2==reach_b%2, 'incompatible opposing trim parity')
    mid = np.linspace(lo,hi,count+1)
    degrees = np.r_[np.linspace(0,lo,reach_a+1)[:-1],mid,np.linspace(hi,total,reach_b+1)[1:]]/r
    xy = center+(r+bias)*(np.cos(degrees)[:,None]*ex+np.sin(degrees)[:,None]*ey)
    lower = np.c_[xy,np.full(len(xy),bottom[0,2])]
    lower[[0,-1]] = bottom[[0,-1]]
    upper = np.c_[xy[reach_a:-reach_b],np.full(count+1,top[0,2])]
    i = np.arange(count)
    strip = np.vstack((upper,lower[reach_a:-reach_b])),np.c_[i,i+1,i+count+2,i+count+1]

    def project(points):
        d = points[:,:2]-center
        points[:,:2] = center+d*(r+tol*.065)/np.linalg.norm(d,axis=1)[:,None]
        return points
    def shoulder_patch(arc,sole,lid):
        direction = arc[-1]-arc[0]
        direction[2] = 0
        direction /= np.linalg.norm(direction)
        axes = np.array([direction,[0.,0.,1.]]).T
        return _transition(arc,np.vstack((sole,lid)),axes,project)
    wa = shoulder_patch(arc_a,lower[:reach_a+1],upper[0])
    wb = shoulder_patch(arc_b,lower[::-1][:reach_b+1],upper[-1])
    # Each transition is independently oriented against the same source.
    waist = _weld([_orient(p,v[f[list(patches[1])]]) for p in (wa,strip,wb)])
    return [_orient(part,v[f[list(group)]]) for part,group in
            zip((seat_a,waist,seat_b,cap_a,cap_b),patches)]
