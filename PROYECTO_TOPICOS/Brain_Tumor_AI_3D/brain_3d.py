"""Visualización anatómica fsaverage5. Marcador didáctico guiado por Grad-CAM, sin registro anatómico."""
from functools import lru_cache
import numpy as np
import plotly.graph_objects as go

@lru_cache(maxsize=1)
def load_atlas():
    from nilearn import datasets
    from nilearn.surface import load_surf_mesh
    atlas = datasets.fetch_surf_fsaverage(mesh='fsaverage5')
    meshes = []
    for path in (atlas.pial_left, atlas.pial_right):
        surf = load_surf_mesh(str(path))
        meshes.append((np.asarray(surf.coordinates, dtype=np.float32),
                       np.asarray(surf.faces, dtype=np.int32)))
    all_pts = np.concatenate([m[0] for m in meshes])
    center = (all_pts.min(0) + all_pts.max(0)) / 2
    scale = float(np.max(all_pts.max(0) - all_pts.min(0)) / 2)
    return [((v-center)/scale, f) for v, f in meshes]

REGIONS = {
    'glioma': ('Glioma: ejemplo en parénquima cerebral, ubicación variable', 0),
    'meningioma': ('Meningioma: ejemplo junto a la superficie meníngea, ubicación variable', 1),
    'pituitary': ('Tumor pituitario: ejemplo en región hipofisaria', 2),
}
VISTAS = {
    'Oblicua': dict(x=1.6,y=1.45,z=0.85),
    'Superior': dict(x=0,y=0,z=2.35),
    'Lateral derecha': dict(x=2.35,y=0.02,z=0.15),
    'Lateral izquierda': dict(x=-2.35,y=0.02,z=0.15),
    'Frontal': dict(x=0.02,y=2.35,z=0.15),
    'Posterior': dict(x=0.02,y=-2.35,z=0.15),
}

def _lesion_irregular(center, radii, label):
    # Superficie orgánica sintética, NO una máscara ni un volumen tumoral medido.
    theta = np.linspace(0, np.pi, 34)
    phi = np.linspace(0, 2*np.pi, 56, endpoint=False)
    tt, pp = np.meshgrid(theta, phi, indexing='ij')
    perturb = (1 + .13*np.sin(3*tt+1.2)*np.cos(4*pp-.4)
                 + .08*np.sin(5*pp+2*tt) + .06*np.cos(7*tt-3*pp))
    xx = center[0] + radii[0]*perturb*np.sin(tt)*np.cos(pp)
    yy = center[1] + radii[1]*perturb*np.sin(tt)*np.sin(pp)
    zz = center[2] + radii[2]*perturb*np.cos(tt)
    verts = np.column_stack((xx.ravel(),yy.ravel(),zz.ravel()))
    n,m=xx.shape
    ii=[]; jj=[]; kk=[]
    for a in range(n-1):
        for b in range(m):
            b2=(b+1)%m
            p=a*m+b; q=a*m+b2; r=(a+1)*m+b; s=(a+1)*m+b2
            ii.extend((p,q)); jj.extend((r,r)); kk.extend((q,s))
    return go.Mesh3d(x=verts[:,0],y=verts[:,1],z=verts[:,2],
        i=ii,j=jj,k=kk, color='#ed3b45', opacity=.95,
        flatshading=False,
        lighting=dict(ambient=.52,diffuse=.72,specular=.27,roughness=.65,fresnel=.12),
        lightposition=dict(x=80,y=20,z=120),
        name='Lesión ilustrativa (no segmentada)',
        hovertemplate=label+'<extra></extra>',showscale=False)

def activation_center(heat, image):
    from scipy.ndimage import label
    a = np.asarray(heat, dtype=float)
    gray = np.asarray(image.convert('L'), dtype=float)
    mask = gray > max(5, np.percentile(gray, 95)*.08)
    yy, xx = np.where(mask)
    if not len(xx) or not np.isfinite(a).all() or a.max() < 1e-6:
        return None
    a = np.where(mask, a, 0)
    if a.max() < 1e-6: return None
    regions, _ = label(a >= .65*a.max())
    peak = np.unravel_index(a.argmax(), a.shape)
    w = np.where(regions == regions[peak], a**2, 0)
    y,x = np.indices(a.shape)
    return (float(np.clip(((x*w).sum()/w.sum()-xx.min())/max(1,xx.max()-xx.min()),0,1)),
            float(np.clip(((y*w).sum()/w.sum()-yy.min())/max(1,yy.max()-yy.min()),0,1)))

def build_brain_figure(clase='notumor', transparencia=0.95, mostrar=True, vista='Superior', centro_cam=None, automatico=False):
    meshes=load_atlas()
    fig=go.Figure()
    for n,(verts,faces) in enumerate(meshes):
        fig.add_trace(go.Mesh3d(x=verts[:,0],y=verts[:,1],z=verts[:,2],
            i=faces[:,0],j=faces[:,1],k=faces[:,2],
            color='#b6c1cb',opacity=float(transparencia),flatshading=False,
            lighting=dict(ambient=.63,diffuse=.66,specular=.09,roughness=.96,fresnel=.05),
            lightposition=dict(x=100,y=70,z=170),
            name=f'Hemisferio {"izquierdo" if n==0 else "derecho"}',
            hoverinfo='name',showscale=False))
    if mostrar and clase in REGIONS and (not automatico or centro_cam is not None):
        label,which=REGIONS[clase]
        allv=np.concatenate([m[0] for m in meshes])
        if which==2:
            center=np.array([0.,.05,float(np.quantile(allv[:,2],.09))]); radii=(.085,.10,.075)
        elif clase == 'glioma':
            # Centro interior de ejemplo, NO calculado desde la imagen.
            v=meshes[0][0]
            center=np.mean(v,axis=0)*.62
            center[0] -= .16
            radii=(.15,.13,.14)
        else:
            # Ejemplo superficial de meningioma sobre un hemisferio.
            v=meshes[1][0]
            idx=np.argmax(v[:,2])
            center=np.array(v[idx],dtype=float)
            center[2] *= .98
            radii=(.12,.12,.075)
        if centro_cam is not None:
            u,v = centro_cam
            lo,hi = allv.min(0),allv.max(0)
            xy = np.array([lo[0]+u*(hi[0]-lo[0]), hi[1]-v*(hi[1]-lo[1])])
            # Nearest cortical projection, then illustrative depth.
            dist = np.linalg.norm(allv[:,:2]-xy,axis=1)
            near = allv[dist <= dist.min()+.045]
            center = near[np.argmax(near[:,2])].copy()
            if clase == 'glioma': center[2] -= .10
            radii = (.09,.09,.07)
            label = 'Región dominante Grad-CAM proyectada; profundidad y tamaño ilustrativos'
        fig.add_trace(_lesion_irregular(center,radii,label))
    fig.update_layout(
        title=dict(text='Atlas fsaverage5 · marcador ilustrativo, NO tumor del paciente',font=dict(size=14)),
        scene=dict(xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False),
                   aspectmode='data',bgcolor='#0e1728',camera=dict(eye=VISTAS.get(vista,VISTAS['Oblicua']), up=dict(x=0,y=1,z=0) if vista=='Superior' else dict(x=0,y=0,z=1), projection=dict(type='orthographic'))),
        paper_bgcolor='#0e1728',font=dict(color='#e5e7eb'),
        margin=dict(l=0,r=0,b=0,t=46),height=650,showlegend=False,
        uirevision=vista)
    return fig
