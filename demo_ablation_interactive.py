"""Démonstration locale, en lecture seule. Aucun entraînement ni inférence.
À placer à la racine du projet, à côté de demo_data/ et experiences_originales/.
Lancer : python -m streamlit run demo_ablation_interactive.py --server.address localhost
"""
from pathlib import Path
import re
import io
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Attention · Segmentation 3D", page_icon="🧠", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "demo_data"
EXP = ROOT / "experiences_originales"
ORGANS = {1:"Foie", 2:"Rein droit", 3:"Rein gauche", 4:"Rate"}
MODELS = {"unet":"U-Net", "attention":"Attention U-Net"}
VARIANTS = {"baseline":"A · Référence", "dice":"B · Dice Loss", "crop":"C · Crops ciblés", "gamma":"D · Crops + gamma"}
RUNS = {"baseline":"essai_300_epochs", "dice":"essai_dice_loss_271_epochs_seed42", "crop":"essai_crop_organ_271_epochs_seed42", "gamma":"essai_crop_gamma_271_epochs_seed42"}
SPLITS = {"test":"Test · indépendant de la sélection", "validation":"Validation"}
VAL = {"baseline":(.5572,.5470), "dice":(.5272,.5331), "crop":(.5234,.5680), "gamma":(.5517,.5484)}
TEST = {"baseline":(.8537,.8517), "crop":(.8267,.8577)}
BLUE, GOLD, GREEN, RED = "#4184ce", "#e7a13c", "#3be5af", "#ff6c78"
INK, MUTED = "#162b40", "#64748b"
COLORS = {"unet":BLUE,"attention":GOLD}
PAGES = ["01 · Comprendre", "02 · Protocole", "03 · Apprentissage", "04 · Résultats", "05 · Explorer les IRM"]

st.markdown('''<style>
.block-container{max-width:1320px;padding-top:1.55rem;padding-bottom:3rem}
.hero{background:linear-gradient(115deg,#112c47,#174a64 68%,#146b71);color:#fff;padding:30px 35px;border-radius:20px;margin:0 0 22px;box-shadow:0 10px 24px #0e33431b}
.hero h1{color:#fff;font-size:clamp(28px,4vw,47px);letter-spacing:-.04em;margin:8px 0 9px;line-height:1.12;padding:0}
.hero p{color:#d7eaf0;font-size:16px;max-width:800px;margin:0;line-height:1.55}
.kicker{font-size:11px;font-weight:800;letter-spacing:.16em;color:#a6eee2;text-transform:uppercase}
.section-tag{font-size:12px;letter-spacing:.13em;font-weight:750;color:#219c91;text-transform:uppercase;margin-top:8px}
.mini{border:1px solid #8da6b84a;border-radius:14px;padding:17px 19px;height:100%;margin-bottom:8px}
.mini strong{display:block;font-size:26px;line-height:1.12;letter-spacing:-.03em;margin:5px 0}.mini small{opacity:.75;font-size:13px}
.strip{display:flex;overflow:hidden;height:42px;border-radius:10px;margin:12px 0 5px;color:white;font-weight:650;font-size:13px}.strip div{display:flex;justify-content:center;align-items:center;text-align:center;padding:2px}
.note{border-left:4px solid #219c91;background:#219c9110;padding:13px 17px;border-radius:0 9px 9px 0;margin:10px 0;line-height:1.5}
[data-testid="stMetric"]{border:1px solid #8da6b84a;padding:13px 15px;border-radius:13px}
[data-testid="stMetricValue"]{font-size:29px} [data-testid="stMetricLabel"]{font-size:13px}
[data-testid="stSidebar"]{border-right:1px solid #8da6b830}
</style>''', unsafe_allow_html=True)


def hero(kicker,title,desc):
    st.markdown(f'<div class="hero"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)


def note(t):
    st.markdown(f'<div class="note">{t}</div>',unsafe_allow_html=True)


def mini(label,val,desc):
    st.markdown(f'<div class="mini"><small>{label}</small><strong>{val}</strong><small>{desc}</small></div>',unsafe_allow_html=True)


def jump(page):
    st.session_state["navigation"] = page


def next_page(page,label):
    st.button(label, on_click=jump, args=(page,), type="primary")


def finish_fig(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def architecture_svg(attention):
    """Four encoder stages, four decoder stages and common bottleneck gate signal."""
    nodes=[]
    def line(x1,y1,x2,y2,c="#9bb1c4",dash="",w=2):
        nodes.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}" fill="none" {dash} marker-end="url(#arrow)"/>')
    def box(x,y,w,h,t,fill,sub=""):
        nodes.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}"/><text x="{x+w/2}" y="{y+22}" text-anchor="middle" fill="white" font-size="13" font-weight="650">{t}</text>')
        if sub:nodes.append(f'<text x="{x+w/2}" y="{y+38}" text-anchor="middle" fill="#e2eef5" font-size="10">{sub}</text>')
    ex=[28,88,148,208]; dx=[748,688,628,568]; yy=[72,145,218,291]; w=124; h=46
    for i in range(3):
        line(ex[i]+w/2,yy[i]+h,ex[i+1]+w/2,yy[i+1],BLUE)
        line(dx[i+1]+w/2,yy[i+1],dx[i]+w/2,yy[i]+h,"#24998b")
    line(ex[3]+w/2,yy[3]+h,450,379,BLUE);line(450,379,dx[3]+w/2,yy[3]+h,"#24998b")
    for i in range(4):
        y=yy[i]+h/2
        if attention and i>0:
            line(ex[i]+w,y,415,y, GOLD);line(485,y,dx[i],y,GOLD)
            nodes.append(f'<rect x="415" y="{y-18}" width="70" height="36" rx="8" fill="#b87923"/><text x="450" y="{y+5}" font-size="13" font-weight="bold" text-anchor="middle" fill="white">Gate {i+1}</text>')
        else:line(ex[i]+w,y,dx[i],y,"#91a7bb",'stroke-dasharray="6 5"')
    if attention:
        # shared context signal runs left of the gates, with branch arrows
        nodes.append('<path d="M450 379 H391 V168 M391 168 H415 M391 241 H415 M391 314 H415" stroke="#a77bc6" stroke-width="2" stroke-dasharray="4 4" fill="none"/>')
        nodes.append('<text x="379" y="348" text-anchor="end" font-size="11" fill="#68449b">contexte g</text>')
    for i in range(4):
        box(ex[i],yy[i],w,h,f"Encodeur {i+1}","#397bb3","caractéristiques")
        box(dx[i],yy[i],w,h,f"Décodeur {i+1}","#238b81","fusion + remontée")
    box(365,379,170,47,"Bottleneck","#65528f","contexte global")
    nodes.extend(['<text x="90" y="32" text-anchor="middle" font-size="13" font-weight="700" fill="#22394e">IRM 3D</text>','<text x="810" y="32" text-anchor="middle" font-size="13" font-weight="700" fill="#22394e">Masques 3D</text>','<text x="450" y="61" text-anchor="middle" font-size="12" fill="#64748b">Skip connections : détails spatiaux</text>'])
    line(90,41,90,72,BLUE);line(810,72,810,41,"#24998b")
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 447"><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6Z" fill="#8fa6b6"/></marker></defs><rect width="900" height="447" rx="16" fill="#f1f6fa"/>'+''.join(nodes)+'</svg>'


def dice(gt,pred,cls):
    a,b=gt==cls,pred==cls
    den=int(a.sum())+int(b.sum())
    return 2*np.count_nonzero(a & b)/den if den else np.nan


def fmt(v):return f"{v:.3f}" if np.isfinite(v) else "N/D"


def discover_cases():
    # Prefer the ordinary folder; support the extra wrapper in the received ZIP.
    found={}
    for folder in (DATA, ROOT/"demo_data_v2"/"demo_data", DATA/"demo_data"):
        for p in sorted(folder.glob("*.npz")):
            m=re.fullmatch(r"(test|validation)_(baseline|crop|dice|gamma)_(\d+)\.npz",p.name)
            if m:found.setdefault(m.groups(),(str(p),None,p.stat().st_mtime_ns))
    # Also support the received archive directly, without extraction.
    for p in sorted(ROOT.glob("demo_data*.zip")):
        try:
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    m=re.fullmatch(r"(test|validation)_(baseline|crop|dice|gamma)_(\d+)\.npz",Path(name).name)
                    if m:found.setdefault(m.groups(),(str(p),name,p.stat().st_mtime_ns))
        except zipfile.BadZipFile:pass
    return found


@st.cache_data(max_entries=3,show_spinner=False)
def read_case(filename,member,modified):
    if member is None:
        with np.load(filename,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    else:
        with zipfile.ZipFile(filename) as z:
            with np.load(io.BytesIO(z.read(member)),allow_pickle=False) as f:d={k:f[k] for k in f.files}
    required=("mri","gt","unet","attention")
    if not all(k in d for k in required):raise ValueError("Clés MRI/masques manquantes")
    if d["gt"].ndim!=3 or any(d[k].shape!=d["gt"].shape for k in required):raise ValueError("Dimensions incohérentes")
    return d


@st.cache_data(show_spinner=False)
def case_scores(filename,member,modified):
    d=read_case(filename,member,modified)
    return {m:{k:dice(d["gt"],d[m],k) for k in ORGANS} for m in MODELS}


def parse_log(text):
    # Same grammar as notebook section 4. Retain the common budget 0–270.
    pattern=re.compile(r"\(epoch:\s*(\d+),\s*split:\s*(train|validation)\)")
    values=re.compile(r"([A-Za-z_0-9]+):\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf)",re.I)
    rows=[]
    for line in text.splitlines():
        match=pattern.search(line)
        if match and 0<=int(match[1])<=270:
            row={"epoch":int(match[1]),"split":match[2]}
            row.update({k:float(v) for k,v in values.findall(line[match.end():])})
            rows.append(row)
    if not rows:return pd.DataFrame(),0
    df=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan)
    dup=int(df.duplicated(["epoch","split"]).sum())
    df=df.drop_duplicates(["epoch","split"],keep="last").sort_values("epoch")
    cls=[f"Class_{i}" for i in ORGANS]
    if all(c in df for c in cls):df["dice_macro"]=df[cls].mean(axis=1,skipna=False)
    return df,dup


def graph_style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#c6d3dd')
    ax.grid(axis='y',alpha=.19); ax.set_axisbelow(True)
    ax.tick_params(labelsize=9,colors=INK)


def plot_scores(table):
    fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained")
    x=np.arange(len(table));width=.30
    for j,m in enumerate(MODELS):
        vals=[row[j] for row in table.values()]
        bars=ax.bar(x+(j-.5)*width,vals,width,color=COLORS[m],label=MODELS[m],zorder=3)
        ax.bar_label(bars,fmt="%.4f",padding=4,fontsize=9,color=INK)
    ax.set_xticks(x,[VARIANTS[v] for v in table]);ax.set_ylim(0,1.08);ax.set_ylabel("Dice macro")
    graph_style(ax);ax.legend(loc="upper center",bbox_to_anchor=(.5,1.11),ncol=2,frameon=False)
    finish_fig(fig)


def plot_history(logs,field,split,title,smooth=1,mark=False):
    fig,ax=plt.subplots(figsize=(7.1,3.5),layout="constrained")
    drawn=False
    for model,df in logs.items():
        if field not in df:continue
        part=df.loc[df.split==split,["epoch",field]].dropna()
        if part.empty:continue
        drawn=True; x=part.epoch+1;y=part[field]
        if smooth>1:
            ax.plot(x,y,color=COLORS[model],alpha=.22,lw=.8)
            ax.plot(x,y.rolling(smooth,min_periods=1).mean(),color=COLORS[model],lw=1.8,label=MODELS[model])
        else:ax.plot(x,y,color=COLORS[model],lw=1.15,label=MODELS[model])
        if mark:
            k=y.idxmax();ax.scatter(part.loc[k,"epoch"]+1,y.loc[k],color=COLORS[model],edgecolor="white",s=55,zorder=5)
    if not drawn:plt.close(fig);st.info("Cette métrique n’est pas présente dans les journaux disponibles.");return
    ax.set_title(title,loc="left",fontsize=11,fontweight="bold",color=INK);ax.set_xlabel("Époque (1–271)")
    ax.set_ylabel("Dice" if field!="Seg_Loss" else "Loss");ax.set_xlim(1,271)
    if field!="Seg_Loss":ax.set_ylim(0,1.02)
    graph_style(ax);ax.legend(frameon=False,fontsize=9,loc="best");finish_fig(fig)


def cut(a,axis,index):return np.take(a,index,axis=axis).T


def contour(ax,mask,color,style="-",lw=1.25):
    if mask.any() and not mask.all():ax.contour(mask.astype(float),levels=[.5],colors=[color],linewidths=lw,linestyles=style,origin=None)


def picture(d,axis,z,organ,mode,gate=None,opacity=.55,truth=True):
    im=cut(d['mri'],axis,z); g=cut(d['gt']==organ,axis,z)
    finite=im[np.isfinite(im)];lo,hi=np.percentile(finite,[2,98]) if finite.size else (0,1)
    if hi<=lo:hi=lo+1e-5
    panels=[("Annotation manuelle",None),("U-Net","unet"),("Attention U-Net","attention")]
    if mode=="IRM seule":panels=[("IRM originale",None)]
    if mode=="Cartes d’attention" and gate:panels.append((gate.replace("attentionblock","Gate "),gate))
    fig,axs=plt.subplots(1,len(panels),figsize=(3.6*len(panels),4),facecolor="#0d1826",layout="constrained",squeeze=False)
    for ax,(title,key) in zip(axs[0],panels):
        ax.imshow(im,cmap="gray",origin="lower",vmin=lo,vmax=hi,interpolation="nearest",aspect="equal")
        if mode!="IRM seule" and (key is None or truth):contour(ax,g,GREEN,lw=1.25)
        if key in MODELS:
            pred=cut(d[key]==organ,axis,z)
            if mode=="Erreurs de segmentation":
                rgba=np.zeros((*g.shape,4),dtype=float)
                rgba[g&~pred]=[1,.76,.18,.72] # FN
                rgba[pred&~g]=[1,.27,.39,.72] # FP
                rgba[g&pred]=[.20,.85,.58,.28]
                ax.imshow(rgba,origin="lower",interpolation="nearest")
            else:contour(ax,pred,RED,style="--",lw=1.4)
        if key==gate and gate is not None:
            h=ax.imshow(cut(d[gate],axis,z),cmap="inferno",origin="lower",vmin=0,vmax=1,alpha=opacity,interpolation="nearest")
            if truth:contour(ax,g,GREEN)
            cb=fig.colorbar(h,ax=ax,shrink=.67,pad=.025);cb.ax.tick_params(colors="#e1e9f2",labelsize=9);cb.set_label("α",color="#e1e9f2")
        ax.set_title(title,color="#f0f5fa",fontsize=11,pad=8);ax.axis("off")
    finish_fig(fig)


files=discover_cases()
with st.sidebar:
    st.markdown("### SEGMENTATION 3D")
    st.caption("U-Net / Attention U-Net · Étude d’ablation")
    page=st.radio("Parcours de la démonstration",PAGES,key="navigation",label_visibility="collapsed")
    st.divider()
    st.caption("CHAOS · IRM T2-SPIR")
    st.markdown("**20 volumes · 4 organes**")
    st.caption(f"{len(files)} cas exportés (patient × configuration). Lecture seule, aucune inférence.")
    st.caption("Code de démonstration · résultats du notebook du 03/12/2026.")

if page==PAGES[0]:
    hero("01 / Comprendre","Peut-on apprendre à mieux regarder ?","Une IRM abdominale, quatre organes à délimiter. Comparons deux réseaux 3D identiques à l’exception de trois portes d’attention.")
    c1,c2,c3=st.columns(3)
    with c1:mini("ENTRÉE","IRM 3D","Un volume de coupes, et non une image isolée.")
    with c2:mini("OBJECTIF","4 organes","Foie, rate et deux reins ; le fond est exclu du Dice macro.")
    with c3:mini("HYPOTHÈSE","+ attention","Filtrer les informations des connexions de saut avant leur fusion.")
    st.subheader("Deux réseaux, une différence architecturale")
    arch=st.radio("Architecture à afficher",["U-Net 3D","Attention U-Net 3D"],index=1,horizontal=True)
    attention=arch=="Attention U-Net 3D"
    st.image(architecture_svg(attention),use_container_width=True)
    st.caption("Schéma simplifié fidèle au code : quatre niveaux, bottleneck commun, première skip connection non filtrée. Les trois gates partagent le signal de contexte du bottleneck.")
    note("<b>Encodeur :</b> apprend des caractéristiques à différentes échelles. <b>Décodeur :</b> reconstruit les masques. <b>Skip connections :</b> transmettent les détails spatiaux. "+("Les trois portes pondèrent ces caractéristiques avant la fusion." if attention else "U-Net les transmet directement, sans porte d’attention."))
    st.subheader("Manipuler une porte d’attention")
    l,r=st.columns([1,1.7])
    with l:
        st.write("Un coefficient α entre 0 et 1 module une caractéristique x. Faites varier α pour voir son effet.")
        gate_kind=st.radio("Type de pondération",["Spatiale (localisée)","Uniforme"],horizontal=True)
        alpha=st.slider("Coefficient d’attention α au centre",0.,1.,.75,.05)
        st.latex(r"\widetilde{x}_i=\alpha_i\odot x_i,\qquad \alpha_i=\sigma(q_i)")
        st.metric("Amplitude restante au centre",f"{alpha*100:.0f} %")
    with r:
        # Purely pedagogical tensor, not a medical image or learned attention map.
        t=np.linspace(-2,2,70);xx,yy=np.meshgrid(t,t)
        feature=np.exp(-((xx+.55)**2+(yy-.3)**2)*2.3)+.50*np.exp(-((xx-.8)**2+(yy+.65)**2)*4)
        feature=feature/feature.max()
        mask=np.full_like(feature,alpha) if gate_kind=="Uniforme" else np.clip(.15+(alpha-.15)*np.exp(-((xx+.55)**2+(yy-.3)**2)*.7),0,1)
        fig,axs=plt.subplots(1,3,figsize=(7.8,2.7),layout="constrained",facecolor="#f1f6fa")
        for ax,a,title,cmap in zip(axs,[feature,mask,feature*mask],["Caractéristique x","Pondération α","Sortie α × x"],["viridis","inferno","viridis"]):
            ax.imshow(a,cmap=cmap,vmin=0,vmax=1);ax.set_title(title,fontsize=10,color=INK);ax.axis("off")
        finish_fig(fig)
        st.caption("Simulation pédagogique : pondération choisie à la main, non issue d’un modèle. Dans le réseau, α est appris et varie spatialement ; ce n’est ni une probabilité d’organe ni une preuve causale.")
    next_page(PAGES[1],"Découvrir le protocole →")

elif page==PAGES[1]:
    hero("02 / Protocole","Une comparaison contrôlée","Même découpage par patient, mêmes conditions au sein de chaque comparaison. Une seule modification d’architecture : les portes d’attention.")
    st.subheader("20 volumes IRM · CHAOS T2-SPIR")
    c1,c2,c3=st.columns(3)
    with c1:mini("ENTRAÎNEMENT","14 / 20","Apprendre les poids du réseau.")
    with c2:mini("VALIDATION","3 / 20","Choisir les checkpoints et comparer les stratégies.")
    with c3:mini("TEST FIGÉ","3 / 20","Évaluer A et C après sélection.")
    st.markdown('<div class="strip"><div style="width:70%;background:#397bb3">70 % · train</div><div style="width:15%;background:#238b81">15 % · val.</div><div style="width:15%;background:#65528f">15 % · test</div></div>',unsafe_allow_html=True)
    st.caption("Validation : 03, 15, 36. Test : 01, 05, 19. Pas de patient partagé entre les ensembles.")
    st.subheader("Du volume au score")
    cols=st.columns(4)
    for c,label,value,desc in zip(cols,["01 · PRÉPARER","02 · APPRENDRE","03 · SÉLECTIONNER","04 · ÉVALUER"],["320×320×40","160×160×32","271 époques","Dice 3D"],["Padding ; normalisation et augmentation à l’entraînement.","Patches 3D, deux réseaux par stratégie.","Budget commun. Max Dice macro sur patch central de validation et checkpoint disponible.","Volumes complets, région réelle hors padding."]):
        with c:mini(label,value,desc)
    st.subheader("Quatre stratégies d’entraînement")
    st.write("Cliquez sur une stratégie pour comprendre ce qui change. Les deux architectures sont évaluées à l’intérieur de chaque stratégie.")
    variant=st.radio("Stratégie",list(VARIANTS),format_func=VARIANTS.get,horizontal=True,key="protocol_variant")
    details={"baseline":("Référence","Cross-Entropy · crops aléatoires","Comparer les architectures dans le protocole d’origine."),"dice":("A → B","Soft Dice Loss · crops aléatoires","Tester une autre fonction de perte, adaptée au recouvrement des masques."),"crop":("A → C","Cross-Entropy · 70 % crops ciblés","Augmenter la fréquence des patches centrés sur les organes ; 30 % restent aléatoires."),"gamma":("C → D","Cross-Entropy · crops ciblés + gamma","Tester une variation aléatoire du contraste en plus des crops ciblés.")}
    a,b,c=details[variant];note(f"<b>{a} — {b}</b><br>{c}")
    if variant in ("crop","gamma"):
        st.markdown('<div class="strip"><div style="width:70%;background:#238b81">70 % · centrés sur organes</div><div style="width:30%;background:#64748b">30 % · aléatoires</div></div>',unsafe_allow_html=True)
    st.caption("SGD, taux initial 0,003, momentum 0,9 ; seed 42. A et C retenues pour le test historique. Validation croisée E0/E1 : démarche distincte, aucun résultat présenté ici.")
    st.subheader("Comment lire le Dice ?")
    c1,c2=st.columns([1.2,1])
    with c1:
        st.latex(r"\mathrm{Dice}(P,G)=\frac{2|P\cap G|}{|P|+|G|}")
        st.write("0 = aucun recouvrement ; 1 = recouvrement parfait. Le Dice macro donne le même poids aux quatre organes, sans le fond.")
    with c2:
        st.markdown("**Autres mesures étudiées** : IoU, précision, sensibilité et HD95 (distance en mm avec l’espacement des voxels).")
    next_page(PAGES[2],"Voir les courbes d’apprentissage →")

elif page==PAGES[2]:
    hero("03 / Apprentissage","Comment les modèles apprennent-ils ?","Lisez les journaux réels d’entraînement. Les courbes permettent de distinguer optimisation, stabilité et généralisation.")
    variant=st.radio("Expérience",list(VARIANTS),format_func=VARIANTS.get,horizontal=True,key="learning_variant")
    logs={}; missing=[]
    for model in MODELS:
        path=EXP/RUNS[variant]/"checkpoints"/model/"loss_log.txt"
        text=path.read_text(encoding="utf-8",errors="replace") if path.is_file() else None
        if text is None:
            missing.append(path)
            upload=st.file_uploader(f"Journal {MODELS[model]} ({VARIANTS[variant]})",type=["txt","log"],key=f"log_{variant}_{model}")
            if upload is not None:text=upload.getvalue().decode("utf-8",errors="replace")
        if text is not None:
            df,dup=parse_log(text)
            if df.empty:st.warning(f"Aucune ligne reconnue pour {MODELS[model]}.")
            else:
                logs[model]=df
                if dup:st.warning(f"{MODELS[model]} : {dup} doublons époque/ensemble ; dernière ligne conservée. Vérifier le journal en cas de reprise.")
    if missing:
        with st.expander("Où placer les journaux ?",expanded=not logs):
            st.write("Les fichiers suivants sont recherchés automatiquement. Vous pouvez aussi les charger ci-dessus.")
            for p in missing:st.code(str(p.relative_to(ROOT)),language="text")
    if not logs:st.info("Aucun journal disponible pour cette stratégie. Les autres pages fonctionnent indépendamment. Aucune courbe fictive n’est affichée.")
    else:
        smooth=st.slider("Lissage (moyenne mobile, en époques)",1,25,1,2)
        st.caption("Lignes fines = données brutes lorsque le lissage est activé. Seules les époques 1–271 sont affichées. Aucun Dice de test pendant l’apprentissage.")
        a,b=st.columns(2)
        with a:plot_history(logs,"Seg_Loss","train","Loss · entraînement",smooth)
        with b:plot_history(logs,"Seg_Loss","validation","Loss · validation",smooth)
        sel=st.selectbox("Dice de validation",[0,*ORGANS],format_func=lambda x:"Macro · quatre organes" if x==0 else ORGANS[x])
        plot_history(logs,"dice_macro" if sel==0 else f"Class_{sel}","validation","Dice · patch central de validation",smooth,mark=sel==0)
        if sel==0:
            rows=[]
            for m,df in logs.items():
                if "dice_macro" in df:
                    v=df[df.split=="validation"].dropna(subset=["dice_macro"])
                    if not v.empty:
                        best=v.sort_values(["dice_macro","epoch"],ascending=[False,True]).iloc[0]
                        rows.append({"Modèle":MODELS[m],"Époque du maximum journalisé":int(best.epoch)+1,"Dice macro":round(best.dice_macro,4)})
            if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
            st.caption("Points = maximum journalisé, pas nécessairement le checkpoint retenu : le notebook exige également que le fichier de poids existe.")
        note("<b>À observer :</b> une baisse de la loss d’entraînement sans amélioration en validation peut signaler un surapprentissage. Ne pas comparer directement les valeurs absolues de Cross-Entropy et Dice Loss ; le Dice de validation fournit une métrique commune.")
    next_page(PAGES[3],"Voir les résultats finaux →")

elif page==PAGES[3]:
    hero("04 / Résultats","L’attention est-elle toujours utile ?","Non : l’effet observé dépend de la stratégie d’entraînement. Les résultats agrégés comptent davantage qu’un seul exemple visuel.")
    c1,c2,c3=st.columns(3)
    with c1:mini("TEST · A","−0,20 pp","Attention − U-Net, référence.")
    with c2:mini("TEST · C","+3,10 pp","Attention − U-Net, crops ciblés.")
    with c3:mini("COMPLEXITÉ","+13,05 %","Paramètres supplémentaires.")
    split=st.radio("Ensemble évalué",["test","validation"],format_func=lambda s:"Test · A et C" if s=="test" else "Validation · A à D",horizontal=True,key="result_split")
    table=TEST if split=="test" else VAL
    st.caption("Résultats historiques du notebook : Dice macro des quatre organes, volumes réels hors padding (3 patients par ensemble). Distincts du Dice sur patch central utilisé pour sélectionner les checkpoints.")
    a,b=st.columns([1.6,1])
    with a:plot_scores(table)
    with b:
        df=pd.DataFrame([{"Stratégie":VARIANTS[v],"U-Net":u,"Attention":at,"Δ (pp)":round(100*(at-u),2)} for v,(u,at) in table.items()])
        st.dataframe(df.round(4),hide_index=True,use_container_width=True)
        note("Comparer les deux architectures dans la <b>même stratégie</b> pour isoler l’effet de l’attention.")
    st.subheader("Par organe : données exportées")
    variant=st.radio("Configuration",list(table),format_func=VARIANTS.get,horizontal=True,key="org_results")
    keys=[k for k in files if k[:2]==(split,variant)]
    if keys:
        data=[]
        with st.spinner("Calcul des Dice sur les masques enregistrés…"):
            for k in sorted(keys):
                try:scores=case_scores(*files[k])
                except Exception as e:st.warning(f"Patient {k[2]} : {e}");continue
                for m,sc in scores.items():
                    for cls,val in sc.items():data.append({"Patient":k[2],"Organe":ORGANS[cls],"Modèle":MODELS[m],"Dice":val})
        if data:
            df=pd.DataFrame(data);pivot=df.groupby(["Organe","Modèle"]).Dice.mean().unstack().reindex(list(ORGANS.values()))
            fig,ax=plt.subplots(figsize=(8,3.2),layout="constrained");x=np.arange(len(pivot))
            for j,m in enumerate(MODELS):
                bars=ax.bar(x+(j-.5)*.33,pivot[MODELS[m]],.33,color=COLORS[m],label=MODELS[m]);ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
            ax.set_xticks(x,pivot.index);ax.set_ylim(0,1.10);ax.set_ylabel("Dice moyen");graph_style(ax);ax.legend(frameon=False,ncol=2);finish_fig(fig)
            st.caption(f"Calcul direct sur {df.Patient.nunique()} patient(s) exporté(s), sans le fond ; données manquantes exclues, pas remplacées par zéro.")
            with st.expander("Détail par patient"):
                st.dataframe(df.pivot(index=["Patient","Organe"],columns="Modèle",values="Dice").round(4),use_container_width=True)
    else:st.info("Pas de volumes exportés pour cet ensemble et cette configuration. Le tableau historique ci-dessus reste disponible.")
    st.subheader("Le coût de l’attention")
    a,b=st.columns(2)
    with a:mini("PARAMÈTRES","1,97 → 2,22 M","1 965 349 → 2 221 832 paramètres entraînables.")
    with b:mini("FORWARD NVIDIA L4","137,81 → 148,31 ms","Latence médiane FP32 sur une entrée 1 × 1 × 320 × 320 × 40 ; +7,62 %.")
    note("<b>Conclusion :</b> les résultats suggèrent un effet dépendant de l’échantillonnage, pas une supériorité systématique. Seulement trois patients de test, trois de validation et une initialisation par configuration : aucune supériorité statistique n’est établie.")
    next_page(PAGES[4],"Explorer les prédictions →")

elif page==PAGES[4]:
    hero("05 / Exploration","Voyager dans un volume IRM","Choisissez un patient, un organe et une stratégie. Comparez les contours, localisez les erreurs et explorez les trois portes d’attention.")
    if not files:
        st.warning("Aucun volume trouvé. Placez demo_data/ ou demo_data_v2 (2).zip à côté de ce script.")
    else:
        splits=[s for s in SPLITS if any(k[0]==s for k in files)]
        # Guided examples only if the corresponding files exist.
        examples=[("01 · Deux bonnes segmentations",("test","baseline","01"),1),("05 · Attention bénéfique (rate)",("test","crop","05"),4),("19 · Attention pas toujours meilleure",("test","baseline","19"),2),("15 · Échec de validation (foie)",("validation","baseline","15"),1)]
        def pick_example(s,v,p,o):
            st.session_state["viewer_split"]=s;st.session_state[f"viewer_variant_{s}"]=v;st.session_state[f"viewer_patient_{s}_{v}"]=p;st.session_state["viewer_organ"]=o
        avail=[e for e in examples if e[1] in files]
        if avail:
            st.caption("PARCOURS GUIDÉ · choisissez un exemple ou explorez librement")
            for col,(label,(s,v,p),o) in zip(st.columns(len(avail)),avail):
                col.button(label,on_click=pick_example,args=(s,v,p,o),use_container_width=True)
        c1,c2,c3,c4=st.columns(4)
        split=c1.selectbox("Ensemble",splits,format_func=SPLITS.get,key="viewer_split")
        variants=[v for v in VARIANTS if any(k[:2]==(split,v) for k in files)]
        variant=c2.selectbox("Stratégie",variants,format_func=VARIANTS.get,key=f"viewer_variant_{split}")
        patients=sorted(k[2] for k in files if k[:2]==(split,variant))
        patient=c3.selectbox("Patient",patients,key=f"viewer_patient_{split}_{variant}")
        organ=c4.selectbox("Organe",list(ORGANS),format_func=ORGANS.get,key="viewer_organ")
        try:d=read_case(*files[split,variant,patient])
        except Exception as e:st.error(f"Impossible de lire le volume : {e}");st.stop()
        gt=d["gt"]; a,b=dice(gt,d["unet"],organ),dice(gt,d["attention"],organ)
        c1,c2,c3=st.columns(3)
        c1.metric(f"U-Net · {ORGANS[organ]}",fmt(a));c2.metric(f"Attention U-Net · {ORGANS[organ]}",fmt(b));c3.metric("Écart de Dice 3D",f"{100*(b-a):+.2f} pp" if np.isfinite(a+b) else "N/D")
        st.caption("Scores calculés sur l’intégralité du volume réel de cet organe, pas uniquement la coupe affichée.")
        gates=[k for k in ("attentionblock2","attentionblock3","attentionblock4") if k in d and d[k].shape==gt.shape]
        modes=["Comparer les contours","Erreurs de segmentation","IRM seule"]+(["Cartes d’attention"] if gates else [])
        mode=st.radio("Mode d’exploration",modes,horizontal=True,key=f"viewer_mode_{bool(gates)}")
        c1,c2,c3=st.columns([1,1,1])
        axis=c1.selectbox("Plan de coupe",[2,1,0],format_func={2:"Axial · z",1:"Coronal · y",0:"Sagittal · x"}.get)
        truth=c2.checkbox("Contour de référence",value=True)
        gate=c3.selectbox("Porte",gates,format_func=lambda k:k.replace("attentionblock","Gate ")) if mode=="Cartes d’attention" and gates else None
        opacity=st.slider("Opacité de la carte",0.,1.,.6,.05) if gate else .6
        sum_axes=tuple(i for i in range(3) if i!=axis); area=(gt==organ).sum(axis=sum_axes)
        default=int(area.argmax()) if area.any() else gt.shape[axis]//2
        zkey=f"slice_{split}_{variant}_{patient}_{organ}_{axis}"
        if zkey not in st.session_state:st.session_state[zkey]=default
        def set_slice(key,v):st.session_state[key]=int(v)
        c1,c2,c3=st.columns([1,1,1.5])
        c1.button("Coupe précédente",on_click=set_slice,args=(zkey,max(0,st.session_state[zkey]-1)),disabled=st.session_state[zkey]==0)
        c2.button("Coupe suivante",on_click=set_slice,args=(zkey,min(gt.shape[axis]-1,st.session_state[zkey]+1)),disabled=st.session_state[zkey]>=gt.shape[axis]-1)
        c3.button("Centrer sur l’organe",on_click=set_slice,args=(zkey,default))
        z=st.slider("Indice de coupe",0,gt.shape[axis]-1,key=zkey) if gt.shape[axis]>1 else 0
        picture(d,axis,z,organ,mode,gate,opacity,truth)
        if mode=="Erreurs de segmentation":st.markdown("🟩 Recouvrement correct · 🟨 Faux négatifs (organe oublié) · 🟥 Faux positifs (prédiction en excès)")
        elif mode!="IRM seule":st.markdown("🟩 Annotation réelle · 🟥 Prédiction (trait pointillé)")
        if axis!=2:st.caption("Vue dans la grille des voxels, sans correction de l’espacement physique : les proportions peuvent être déformées.")
        if gate:note("La couleur représente α, entre 0 et 1, dans une porte d’attention. Il s’agit d’une modulation des features, et non d’une probabilité de segmentation. Même une forte activation peut accompagner un échec.")
        elif not gates:st.caption("Pas de cartes d’attention exportées pour ce cas.")
        st.subheader("Tous les organes de ce patient")
        rows=[]
        for cls,name in ORGANS.items():
            u,at=dice(gt,d["unet"],cls),dice(gt,d["attention"],cls)
            rows.append({"Organe":name,"U-Net":u,"Attention U-Net":at,"Δ (pp)":100*(at-u)})
        st.dataframe(pd.DataFrame(rows).round(4),hide_index=True,use_container_width=True)
        st.caption("Les exemples guidés sont illustratifs, pas une sélection représentative. Le tableau agrégé de la page Résultats est la base de la conclusion.")
