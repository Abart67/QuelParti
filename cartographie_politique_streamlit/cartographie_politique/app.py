import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ------------------------------------------------------------
# Configuration et données
# ------------------------------------------------------------
st.set_page_config(
    page_title="Cartographie politique",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Volet latéral maintenu ouvert (sélecteurs CSS Streamlit susceptibles d'évoluer).
st.markdown("""
<style>
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] {display: none;}
[data-testid="stSidebar"] {min-width: 290px; max-width: 290px;}
</style>
""", unsafe_allow_html=True)

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "positions_references.csv"

QUESTIONS = [
    ("Q1", "Capitalisme et propriété", "Dans les secteurs stratégiques de l'économie (énergie, transports, banques, industrie), l'État devrait pouvoir prendre le contrôle des grandes entreprises privées, y compris par la nationalisation."),
    ("Q2", "Redistribution", "Il faudrait augmenter significativement la fiscalité sur les hauts revenus et les patrimoines les plus importants afin de réduire les inégalités économiques."),
    ("Q3", "Services publics", "L'État devrait renforcer les services publics, même si cela implique une augmentation des dépenses publiques et des prélèvements obligatoires."),
    ("Q4", "Pouvoir dans l'entreprise", "Les salariés devraient disposer d'un pouvoir de décision beaucoup plus important dans la gestion et les orientations stratégiques des entreprises."),
    ("Q5", "Marché du travail", "Le droit du travail devrait être davantage protecteur, même si cela limite la flexibilité des entreprises dans leurs recrutements et leurs licenciements."),
    ("Q6", "Écologie et économie", "La transition écologique doit pouvoir imposer une transformation profonde du système productif, même au prix de restrictions à certaines activités économiques."),
    ("Q7", "Immigration", "La France devrait faciliter davantage l'immigration et renforcer les droits sociaux et politiques des personnes étrangères résidant sur son territoire."),
    ("Q8", "Libertés individuelles", "La protection des libertés individuelles et des droits des minorités doit primer, même lorsque cela entre en contradiction avec certaines normes culturelles ou traditions majoritaires."),
    ("Q9", "Défense et relations internationales", "La France devrait renforcer son autonomie stratégique et sa capacité militaire, y compris en augmentant les dépenses de défense si nécessaire."),
    ("Q10", "Souveraineté et intégration européenne", "Les États membres devraient récupérer une part importante des compétences transférées à l'Union européenne afin de retrouver leur souveraineté politique et économique."),
]
CODES = [q[0] for q in QUESTIONS]
LABELS = [q[1] for q in QUESTIONS]
SCALE_LABELS = {1:"Tout à fait contre", 2:"Plutôt contre", 3:"Neutre / nuancé", 4:"Plutôt pour", 5:"Tout à fait pour"}
COLORS = {
    "Vous":"#16A34A", "Reconquête":"#7C3AED", "RN":"#DC2626", "LR":"#64748B",
    "Place publique":"#0D9488", "LFI":"#E11D48", "NPA-L'Anticapitaliste":"#991B1B",
    "Les Écologistes":"#65A30D", "PCF (Fabien Roussel)":"#B91C1C", "Horizons":"#2563EB"
}

@st.cache_data
def load_references():
    frame = pd.read_csv(DATA_FILE, index_col=0)
    frame.index = frame.index.astype(str)
    for c in CODES:
        if c not in frame.columns:
            frame[c] = np.nan
    return frame[CODES].apply(pd.to_numeric, errors="coerce").clip(1,5)

refs = load_references()

def distance(a, b):
    a = pd.Series(a, index=CODES, dtype=float)
    b = pd.Series(b, index=CODES, dtype=float)
    valid = a.notna() & b.notna()
    if not valid.any():
        return np.nan
    return float((a[valid] - b[valid]).abs().mean() / 4)

def proximity(a, b):
    d = distance(a,b)
    return np.nan if pd.isna(d) else 100 * (1-d)

def valid_profile(profile):
    return pd.Series(profile, index=CODES, dtype=float).reindex(CODES).clip(1,5)

def get_respondent():
    return valid_profile(st.session_state.get("answers", {}))

def profile_table(profile_name, profile):
    row = pd.DataFrame([valid_profile(profile)], index=[profile_name])
    return row

def label_positions(names, xs, ys, xr, yr, width_px=1000, height_px=600, char_px=7.5, line_px=16, marker_px=14):
    """Choisit pour chaque point la position d'étiquette qui évite les chevauchements (méthode gloutonne)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    sx = (xr[1] - xr[0]) / width_px
    sy = (yr[1] - yr[0]) / height_px
    m = marker_px / 2

    def box(i, pos):
        w, h, gap = len(names[i]) * char_px, line_px, m + 3
        cx, cy = xs[i] / sx, ys[i] / sy
        if pos == "top center":
            return (cx - w/2, cy + gap, cx + w/2, cy + gap + h)
        if pos == "bottom center":
            return (cx - w/2, cy - gap - h, cx + w/2, cy - gap)
        if pos == "middle right":
            return (cx + gap, cy - h/2, cx + gap + w, cy + h/2)
        return (cx - gap - w, cy - h/2, cx - gap, cy + h/2)

    def overlap(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    markers = [(xs[i]/sx - m, ys[i]/sy - m, xs[i]/sx + m, ys[i]/sy + m) for i in range(len(names))]
    placed, result = [], {}
    for i in np.argsort(-np.abs(ys)):
        prefs = ["top center", "bottom center", "middle right", "middle left"]
        if ys[i] < 0:
            prefs = ["bottom center", "top center", "middle right", "middle left"]
        best = None
        for pos in prefs:
            b = box(i, pos)
            pen = sum(overlap(b, markers[j]) for j in range(len(names)) if j != i)
            pen += 3 * sum(overlap(b, p) for p in placed)
            pen += 5 * ((b[0] < xr[0]/sx) + (b[2] > xr[1]/sx) + (b[1] < yr[0]/sy) + (b[3] > yr[1]/sy))
            if best is None or pen < best[0]:
                best = (pen, pos, b)
        placed.append(best[2])
        result[i] = best[1]
    return [result[i] for i in range(len(names))]


def pca_figure(respondent=None):
    # ACP sur les références uniquement ; le répondant est projeté comme individu supplémentaire.
    medians = refs.median()
    X = refs.fillna(medians)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    if min(Z.shape) < 2:
        return None, None
    pca = PCA(n_components=2)
    coords = pca.fit_transform(Z)
    names = list(refs.index)
    xs, ys = list(coords[:, 0]), list(coords[:, 1])

    respondent_coord = None
    if respondent is not None and respondent.notna().any():
        r = valid_profile(respondent).fillna(medians)
        respondent_coord = pca.transform(scaler.transform(pd.DataFrame([r], columns=CODES)))[0]
        names.append("Vous")
        xs.append(respondent_coord[0])
        ys.append(respondent_coord[1])

    # Axes symétriques autour de zéro : les deux axes se croisent au centre du graphique.
    lim_x = max(np.abs(xs).max() * 1.3, 1.0)
    lim_y = max(np.abs(ys).max() * 1.4, 1.0)
    xr, yr = (-lim_x, lim_x), (-lim_y, lim_y)
    positions = label_positions(names, xs, ys, xr, yr)

    fig = go.Figure()
    n = len(refs)
    fig.add_trace(go.Scatter(
        x=xs[:n], y=ys[:n], mode="markers+text", text=names[:n], textposition=positions[:n],
        textfont=dict(size=13, color="#1E293B"),
        marker=dict(size=13, color=[COLORS.get(name, "#64748B") for name in names[:n]],
                    line=dict(width=1.5, color="white")),
        hovertemplate="<b>%{text}</b><br>Axe 1 : %{x:.2f}<br>Axe 2 : %{y:.2f}<extra></extra>",
        showlegend=False,
    ))
    if respondent_coord is not None:
        fig.add_trace(go.Scatter(
            x=[xs[n]], y=[ys[n]], mode="markers+text", text=["<b>Vous</b>"], textposition=positions[n],
            textfont=dict(size=14, color=COLORS["Vous"]),
            marker=dict(size=20, color=COLORS["Vous"], symbol="star", line=dict(width=1, color="white")),
            hovertemplate="<b>Vous</b><br>Axe 1 : %{x:.2f}<br>Axe 2 : %{y:.2f}<extra></extra>",
            showlegend=False,
        ))

    def axis(title, rng):
        return dict(
            range=[float(v) for v in rng], showgrid=False, showline=False, showticklabels=False, ticks="",
            zeroline=True, zerolinecolor="#334155", zerolinewidth=1.6,
            title=dict(text=title, font=dict(size=13, color="#475569"), standoff=12),
        )

    fig.update_layout(
        xaxis=axis(f"Axe 1 ({pca.explained_variance_ratio_[0]*100:.0f} % de la variance)", xr),
        yaxis=axis(f"Axe 2 ({pca.explained_variance_ratio_[1]*100:.0f} % de la variance)", yr),
        height=600, showlegend=False, hovermode="closest",
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=60, r=30, t=20, b=60),
    )
    return fig, pca


def reference_order():
    """Ordre fixe des pointes du radar (moyenne des notes sur Q1–Q8), pour que sa forme soit comparable d'un profil à l'autre."""
    return refs[CODES[:8]].mean(axis=1).sort_values(kind="stable").index.tolist()


def proximity_radar(profile, profile_name="Vous"):
    """Radar à une seule toile : chaque pointe est un parti, la valeur est l'indice de proximité (0 à 100)."""
    scores_by_name = dict(nearest_references(profile, exclude=profile_name if profile_name in refs.index else None))
    names = [name for name in reference_order() if name in scores_by_name]
    if not names:
        return None
    scores = [scores_by_name[name] for name in names]
    fig = go.Figure(go.Scatterpolar(
        r=scores + [scores[0]], theta=names + [names[0]],
        mode="lines+markers", fill="toself", name="Indice de proximité",
        line=dict(color=COLORS["Vous"], width=3),
        fillcolor="rgba(22,163,74,0.22)",
        marker=dict(size=9, color=COLORS["Vous"]),
        hovertemplate="<b>%{theta}</b><br>Proximité : %{r:.1f} / 100<extra></extra>",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], dtick=20, gridcolor="rgba(120,120,120,0.25)"),
            angularaxis=dict(tickfont=dict(size=13)),
        ),
        height=540, showlegend=False, margin=dict(l=100, r=100, t=40, b=40),
    )
    return fig


def nearest_references(profile, exclude=None):
    out=[]
    for name, row in refs.iterrows():
        if name == exclude:
            continue
        score=proximity(profile,row)
        if pd.notna(score):
            out.append((name,score))
    return sorted(out,key=lambda x:x[1],reverse=True)

def cluster_analysis():
    X=refs.copy()
    X=X.fillna(X.median())
    if len(X)<3:
        return None, None, None
    D=pdist(X.values, metric="cityblock")
    Z=linkage(D, method="average")
    k=min(3,len(X)-1)
    labels=fcluster(Z,t=k,criterion="maxclust")
    return Z, labels, X

def render_proximity(profile, profile_name):
    ranking=nearest_references(profile, exclude=profile_name if profile_name in refs.index else None)
    if not ranking:
        st.info("Aucune comparaison possible : profil trop incomplet.")
        return
    st.subheader("Références les plus proches")
    cols=st.columns(min(3,len(ranking)))
    for i,(name,score) in enumerate(ranking[:3]):
        with cols[i]:
            st.metric(name, f"{score:.1f} / 100", help="Indice de proximité fondé sur la distance de Manhattan normalisée. Ce n'est pas une probabilité de vote ou d'adhésion.")
    with st.expander("Afficher le classement complet"):
        st.dataframe(pd.DataFrame(ranking,columns=["Référence","Indice de proximité"]).assign(**{"Indice de proximité":lambda d:d["Indice de proximité"].round(1)}), hide_index=True, use_container_width=True)

def render_profile_page(profile_name, profile, is_respondent=False):
    st.title("Votre profil politique" if is_respondent else f"Profil : {profile_name}")
    st.caption("Les positions des partis sont des estimations provisoires à vérifier et corriger. Elles ne constituent pas des mesures objectives.")
    if is_respondent:
        render_proximity(profile, profile_name)
    else:
        render_proximity(profile, profile_name)
    st.divider()
    st.subheader("Votre proximité avec chaque parti" if is_respondent else f"Proximité de {profile_name} avec les autres partis")
    prox_fig = proximity_radar(profile, profile_name)
    if prox_fig is not None:
        _, radar_col, _ = st.columns([1, 3, 1])
        with radar_col:
            st.plotly_chart(prox_fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Chaque pointe correspond à un parti ; plus elle s'éloigne du centre, plus le profil en est proche (indice de 0 à 100, calculé sur les dix questions comme le classement ci-dessus). Les partis sont placés dans un ordre fixe pour que la forme du radar reste comparable d'un profil à l'autre.")
    st.divider()
    st.subheader("Position dans le paysage politique")
    fig,_=pca_figure(profile if is_respondent else None)
    if fig:
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
        st.caption("L’ACP est calculée sur les références uniquement ; votre profil est projeté comme individu supplémentaire. Les axes se croisent à l’origine (moyenne des références) et la part de variance expliquée figure dans leur titre.")
    if not is_respondent:
        st.subheader("Ce qui caractérise cette référence")
        means = refs.mean()
        stds = refs.std(ddof=1).replace(0, np.nan)
        zscores = ((valid_profile(profile) - means) / stds).dropna().sort_values(key=lambda x: x.abs(), ascending=False)
        if len(zscores):
            zdf = pd.DataFrame({
                "Thème": [dict((c, label) for c, label, _ in QUESTIONS)[c] for c in zscores.index],
                "Écart standardisé": zscores.values.round(2),
                "Lecture": ["Au-dessus de la moyenne" if v > 0 else "En dessous de la moyenne" for v in zscores.values]
            })
            st.dataframe(zdf, hide_index=True, use_container_width=True)
            st.caption("Écart calculé par rapport à la moyenne des références. Il s'agit d'un score Z descriptif, pas d'un V-test.")
        st.info("La page d'une référence reprend le même radar de proximité et la même carte factorielle, en prenant ce parti comme profil de départ.")

# ------------------------------------------------------------
# Etat de session et navigation
# ------------------------------------------------------------
if "page" not in st.session_state: st.session_state.page="Questionnaire"
if "answers" not in st.session_state: st.session_state.answers={}
if "selected_reference" not in st.session_state: st.session_state.selected_reference=None

with st.sidebar:
    st.title("⚖️ Cartographie politique")
    st.caption("Explorer les proximités entre votre profil et les références politiques.")
    page=st.radio("Navigation",["Questionnaire","Résultats","Références","Méthodologie"],
                  index=["Questionnaire","Résultats","Références","Méthodologie"].index(st.session_state.page))
    st.session_state.page=page
    st.divider()
    st.markdown("**Échelle de réponse**")
    for n,label in SCALE_LABELS.items():
        st.caption(f"{n} — {label}")
    st.divider()
    st.caption("Les positions des références sont modifiables dans `positions_references.csv`.")

if st.session_state.page=="Questionnaire":
    st.title("Quel est votre positionnement politique ?")
    st.write("Répondez à ces dix questions pour découvrir les partis et personnalités politiques dont les positions se rapprochent le plus des vôtres.")
    st.info("Il n'y a pas de bonne ou de mauvaise réponse. « Ne sait pas / ne souhaite pas répondre » est traité comme une réponse manquante, et non comme une position neutre.")
    with st.form("questionnaire"):
        answers={}
        for i,(code,label,wording) in enumerate(QUESTIONS, start=1):
            st.markdown(f"### {i}. {label}")
            st.write(wording)
            current=st.session_state.answers.get(code,0)
            options=["Ne sait pas / ne souhaite pas répondre"]+[f"{n} — {SCALE_LABELS[n]}" for n in range(1,6)]
            choice=st.radio("Votre position",options,index=current, key=f"form_{code}", horizontal=False, label_visibility="collapsed")
            answers[code]=None if choice.startswith("Ne sait") else int(choice[0])
            st.divider()
        submitted=st.form_submit_button("Valider mes réponses et afficher les résultats", type="primary", use_container_width=True)
    if submitted:
        st.session_state.answers=answers
        st.session_state.page="Résultats"
        st.rerun()

elif st.session_state.page=="Résultats":
    profile=get_respondent()
    if not profile.notna().any():
        st.title("Vos résultats")
        st.warning("Vous n'avez pas encore validé le questionnaire.")
        if st.button("Répondre au questionnaire",type="primary"):
            st.session_state.page="Questionnaire"; st.rerun()
    else:
        render_profile_page("Vous",profile,True)
        st.divider()
        st.subheader("Explorer une référence")
        st.write("Sélectionnez un parti pour ouvrir sa page de profil détaillée.")
        grid=st.columns(3)
        for i,name in enumerate(refs.index):
            with grid[i%3]:
                if st.button(f"Voir {name}",key=f"open_{i}",use_container_width=True):
                    st.session_state.selected_reference=name
                    st.session_state.page="Références"
                    st.rerun()

elif st.session_state.page=="Références":
    st.title("Références politiques")
    st.write("Chaque référence dispose d'une page de profil construite sur le même modèle que celle du répondant.")
    selected=st.selectbox("Choisir une référence",list(refs.index),
                          index=list(refs.index).index(st.session_state.selected_reference) if st.session_state.selected_reference in refs.index else 0)
    st.session_state.selected_reference=selected
    render_profile_page(selected,refs.loc[selected],False)
    st.divider()
    st.subheader("Toutes les références")
    cols=st.columns(3)
    for i,name in enumerate(refs.index):
        with cols[i%3]:
            if st.button(f"Ouvrir le profil · {name}",key=f"ref_{i}",use_container_width=True):
                st.session_state.selected_reference=name
                st.rerun()

elif st.session_state.page=="Méthodologie":
    st.title("Méthodologie et limites")
    st.markdown("""
### Indice de proximité
La proximité entre deux profils est calculée à partir de la distance de Manhattan, normalisée entre 0 et 1, sur les questions renseignées par les deux profils :

\\[
d(x,p)=\\frac{1}{q}\\sum_{j\\in J_{xp}}\\frac{|x_j-p_j|}{4}
\\]

L'indice affiché est \\(100(1-d)\\). Il s'agit d'un score descriptif de proximité, pas d'une probabilité de vote ou d'adhésion.

### Plan factoriel
L'ACP est calculée sur les références politiques. Le répondant est projeté ensuite comme individu supplémentaire : ses réponses ne modifient pas les axes factoriels.

### Radar de proximité
Chaque pointe du radar est un parti et sa valeur est l'indice de proximité avec le profil affiché, calculé comme ci-dessus à partir des dix questions. Le radar ne comporte qu'une seule toile. Les partis sont placés dans un ordre fixe (selon la moyenne de leurs notes sur Q1–Q8) afin que sa forme soit comparable d'un profil à l'autre.

### Limites
- Les réponses sont ordinales ; l'ACP les traite ici comme des valeurs numériques quasi-quantitatives.
- Les notes attribuées aux partis sont des codages interprétatifs provisoires.
- Les positions peuvent évoluer selon les déclarations, les programmes et les personnes qui incarnent les partis.
- Les questions 9 et 10 regroupent plusieurs dimensions politiques et mériteraient éventuellement d'être séparées.
- Les valeurs manquantes sont ignorées dans chaque comparaison de distance ; aucun « ne sait pas » n'est transformé en neutralité.
""")
    st.subheader("Familles de références")
    Z, labels, X=cluster_analysis()
    if Z is not None:
        fig=go.Figure()
        ddata=dendrogram(Z,labels=list(X.index),no_plot=True)
        # Tracé simplifié du dendrogramme avec les segments calculés par scipy
        for xs,ys in zip(ddata["icoord"],ddata["dcoord"]):
            fig.add_trace(go.Scatter(x=xs,y=ys,mode="lines",line=dict(color="#64748B"),showlegend=False,hoverinfo="skip"))
        fig.update_layout(title="Classification hiérarchique des références (distance de Manhattan, lien moyen)",
                          xaxis=dict(showticklabels=False,title="Références"),yaxis_title="Distance",height=480)
        st.plotly_chart(fig,use_container_width=True)
        cluster_df=pd.DataFrame({"Référence":X.index,"Famille":labels})
        st.dataframe(cluster_df.sort_values("Famille"),hide_index=True,use_container_width=True)

        st.subheader("Thèmes qui distinguent les familles")
        eta_rows=[]
        v_rows=[]
        N=len(X)
        for code,label,_ in QUESTIONS:
            vals=X[code].astype(float)
            grand=vals.mean()
            ss_total=((vals-grand)**2).sum()
            ss_between=0.0
            for cl in sorted(np.unique(labels)):
                group=vals[np.asarray(labels)==cl]
                ss_between += len(group)*(group.mean()-grand)**2
            eta=(ss_between/ss_total) if ss_total>0 else np.nan
            eta_rows.append({"Thème":label,"Eta carré (η²)":round(eta,3) if pd.notna(eta) else np.nan})
            # V-test descriptif pour chaque modalité et famille (approximation normale hypergéométrique).
            for cl in sorted(np.unique(labels)):
                mask=np.asarray(labels)==cl
                n=int(mask.sum())
                for modality in range(1,6):
                    total=int((vals==modality).sum())
                    observed=int(((vals==modality).to_numpy() & mask).sum())
                    pmod=total/N if N else 0
                    expected=n*pmod
                    variance=n*pmod*(1-pmod)*(N-n)/(N-1) if N>1 else 0
                    v=(observed-expected)/np.sqrt(variance) if variance>0 else np.nan
                    if pd.notna(v):
                        v_rows.append({"Famille":int(cl),"Thème":label,"Modalité":modality,"V-test":round(float(v),2)})
        eta_df=pd.DataFrame(eta_rows).sort_values("Eta carré (η²)",ascending=False)
        st.markdown("**Pouvoir discriminant des thèmes (η²)**")
        st.dataframe(eta_df,hide_index=True,use_container_width=True)
        st.caption("η² mesure ici la part de variance de chaque question associée aux différences entre familles de références.")
        if v_rows:
            vdf=pd.DataFrame(v_rows)
            vdf["|V|"]=vdf["V-test"].abs()
            st.markdown("**Modalités surreprésentées ou sous-représentées (V-tests)**")
            st.dataframe(vdf.sort_values("|V|",ascending=False).drop(columns="|V|").head(30),hide_index=True,use_container_width=True)
            st.caption("Les V-tests sont indicatifs : les familles sont petites et construites à partir des mêmes positions. Ils servent à décrire les profils, pas à établir une inférence statistique.")
        st.caption("La classification porte uniquement sur les références, jamais sur les répondants.")
    else:
        st.info("Pas assez de références pour calculer une classification.")

