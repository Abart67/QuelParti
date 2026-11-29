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

def radar_chart(profiles, title="Comparaison des profils"):
    fig = go.Figure()
    theta = LABELS + [LABELS[0]]
    for name, values in profiles.items():
        vals = valid_profile(values).tolist()
        fig.add_trace(go.Scatterpolar(
            r=vals+[vals[0]], theta=theta, fill="toself",
            name=name, line=dict(color=COLORS.get(name, None), width=2),
            opacity=0.82
        ))
    fig.update_layout(
        title=title, polar=dict(radialaxis=dict(visible=True, range=[1,5], dtick=1)),
        height=520, legend=dict(orientation="h", y=-0.18),
        margin=dict(l=40,r=40,t=60,b=90)
    )
    return fig

def thematic_chart(question, respondent=None, highlight=None):
    """Un graphique par question : partis en ordonnée, modalités en abscisse."""
    code, label, wording = question
    fig = go.Figure()
    party_names = list(refs.index)
    y_names = party_names.copy()
    # Le répondant apparaît comme une ligne distincte, en tête du graphique.
    if respondent is not None and pd.notna(respondent.get(code)):
        y_names = ["Vous"] + y_names
        fig.add_trace(go.Scatter(
            x=[SCALE_LABELS[int(respondent[code])]], y=["Vous"],
            mode="markers", name="Vous",
            marker=dict(size=15, color=COLORS["Vous"], symbol="star",
                        line=dict(width=1, color="white")),
            hovertemplate=f"<b>Vous</b><br>Position : {int(respondent[code])} — {SCALE_LABELS[int(respondent[code])]}<extra></extra>"
        ))
    for name in party_names:
        value = refs.loc[name, code]
        if pd.isna(value):
            continue
        modality = SCALE_LABELS[int(value)]
        fig.add_trace(go.Scatter(
            x=[modality], y=[name], mode="markers", name=name,
            marker=dict(size=14 if name == highlight else 11,
                        color=COLORS.get(name, "#64748B"),
                        line=dict(width=2 if name == highlight else 0, color="#111827")),
            hovertemplate=f"<b>{name}</b><br>Position : {int(value)} — {modality}<extra></extra>"
        ))
    fig.update_layout(
        title=label,
        height=max(300, 38 * len(y_names) + 100),
        margin=dict(l=20, r=25, t=48, b=35),
        xaxis=dict(title="Modalité de réponse", categoryorder="array",
                   categoryarray=[SCALE_LABELS[i] for i in range(1,6)],
                   showgrid=True, tickangle=0),
        yaxis=dict(title=None, categoryorder="array", categoryarray=y_names,
                   autorange="reversed", showgrid=False),
        showlegend=False, hovermode="closest"
    )
    return fig


def all_thematic_charts(respondent=None, highlight=None):
    for q in QUESTIONS:
        st.plotly_chart(thematic_chart(q, respondent, highlight), use_container_width=True, config={"displayModeBar":False})
        st.caption(q[2])


def pca_figure(respondent=None, selected=None):
    # ACP sur les références uniquement ; le répondant est projeté comme individu supplémentaire.
    X = refs.copy()
    medians = X.median()
    X = X.fillna(medians)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    if min(Z.shape[0], Z.shape[1]) < 2:
        return None, None
    pca = PCA(n_components=2)
    coords = pca.fit_transform(Z)
    fig = go.Figure()
    for i, name in enumerate(refs.index):
        fig.add_trace(go.Scatter(
            x=[coords[i,0]], y=[coords[i,1]], mode="markers+text",
            text=[name], textposition="top center", name=name,
            marker=dict(size=13, color=COLORS.get(name, "#64748B"),
                        line=dict(width=1, color="white")),
            hovertemplate=f"<b>{name}</b><br>Axe 1 : {coords[i,0]:.2f}<br>Axe 2 : {coords[i,1]:.2f}<extra></extra>"
        ))
    if respondent is not None and respondent.notna().any():
        r = valid_profile(respondent).fillna(medians)
        respondent_coord = pca.transform(scaler.transform(pd.DataFrame([r], columns=CODES)))[0]
        fig.add_trace(go.Scatter(
            x=[respondent_coord[0]], y=[respondent_coord[1]], mode="markers+text",
            text=["Vous"], textposition="bottom center", name="Vous",
            marker=dict(size=18, color=COLORS["Vous"], symbol="star",
                        line=dict(width=1, color="white")),
            hovertemplate=f"<b>Vous</b><br>Axe 1 : {respondent_coord[0]:.2f}<br>Axe 2 : {respondent_coord[1]:.2f}<extra></extra>"
        ))

    # Intitulés interprétatifs établis à partir des contributions observées dans la matrice actuelle.
    # Ils sont accompagnés des pourcentages de variance pour éviter de surinterpréter les axes.
    pc1_label = "Économie et société (Q1–Q8)"
    pc2_label = "Souveraineté européenne (Q10) / écologie et défense (Q6, Q9)"
    xvals = coords[:,0]
    yvals = coords[:,1]
    padx = max((xvals.max()-xvals.min())*0.18, 0.6)
    pady = max((yvals.max()-yvals.min())*0.18, 0.6)
    fig.update_layout(
        title="Carte factorielle des références politiques",
        xaxis=dict(title=f"{pc1_label} · Axe 1 ({pca.explained_variance_ratio_[0]*100:.1f} %)",
                   zeroline=False, showgrid=True, gridcolor="rgba(120,120,120,0.18)",
                   range=[xvals.min()-padx, xvals.max()+padx],
                   showline=True, linecolor="#64748B", ticks="outside"),
        yaxis=dict(title=f"{pc2_label} · Axe 2 ({pca.explained_variance_ratio_[1]*100:.1f} %)",
                   zeroline=False, showgrid=True, gridcolor="rgba(120,120,120,0.18)",
                   range=[yvals.min()-pady, yvals.max()+pady],
                   showline=True, linecolor="#64748B", ticks="outside"),
        shapes=[
            dict(type="line", x0=0, x1=0, y0=yvals.min()-pady, y1=yvals.max()+pady,
                 line=dict(color="#64748B", width=1.2, dash="dash")),
            dict(type="line", x0=xvals.min()-padx, x1=xvals.max()+padx, y0=0, y1=0,
                 line=dict(color="#64748B", width=1.2, dash="dash")),
        ],
        height=650, legend=dict(orientation="h", y=-0.2),
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=65, r=35, t=70, b=100),
    )
    return fig, pca


def proximity_radar(profile, profile_name="Vous"):
    """Radar dont chaque pointe est une référence et la valeur le score de proximité."""
    ranking = nearest_references(profile, exclude=profile_name if profile_name in refs.index else None)
    if not ranking:
        return None
    names = [name for name, _ in ranking]
    scores = [score for _, score in ranking]
    fig = go.Figure(go.Scatterpolar(
        r=scores + [scores[0]], theta=names + [names[0]],
        mode="lines+markers", fill="toself", name="Indice de proximité",
        line=dict(color=COLORS["Vous"], width=3),
        marker=dict(size=8, color=COLORS["Vous"]),
        hovertemplate="<b>%{theta}</b><br>Proximité : %{r:.1f} / 100<extra></extra>"
    ))
    fig.update_layout(
        title="Proximité avec chaque référence",
        polar=dict(radialaxis=dict(visible=True, range=[0,100], dtick=20,
                                   ticksuffix="", gridcolor="rgba(120,120,120,0.2)")),
        height=470, showlegend=False, margin=dict(l=45,r=45,t=65,b=45)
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
    st.subheader("Votre profil comparé aux références" if is_respondent else "Ce profil comparé aux autres références")
    radar_cols = st.columns(2)
    with radar_cols[0]:
        st.plotly_chart(radar_chart({profile_name: profile}, title="Votre position sur les dix thèmes"),
                        use_container_width=True, config={"displayModeBar":False})
        st.caption("Ce radar présente uniquement votre profil : chaque pointe correspond à une question, sur l'échelle de 1 à 5.")
    with radar_cols[1]:
        prox_fig = proximity_radar(profile, profile_name)
        if prox_fig is not None:
            st.plotly_chart(prox_fig, use_container_width=True, config={"displayModeBar":False})
            st.caption("Chaque pointe correspond à un parti. La distance au centre représente l'indice de proximité (0 à 100).")
    st.divider()
    st.subheader("Positionnement sur les dix questions")
    st.write("Chaque graphique représente une question : les partis sont listés verticalement et positionnés sous la modalité qu’ils ont choisie. Votre réponse apparaît également lorsque vous consultez vos résultats.")
    all_thematic_charts(profile if is_respondent else None, highlight=None if is_respondent else profile_name)
    st.divider()
    st.subheader("Position dans le paysage politique")
    fig,_=pca_figure(profile if is_respondent else None)
    if fig:
        st.plotly_chart(fig,use_container_width=True)
        st.caption("L’ACP est calculée sur les références uniquement ; votre profil est projeté comme individu supplémentaire. Les axes sont centrés sur zéro. Les intitulés résument les questions qui contribuent le plus à chaque dimension ; ils ne constituent pas des catégories politiques absolues.")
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
        st.info("La page d'une référence reprend les mêmes graphiques thématiques et le radar, en prenant ce parti comme profil de départ.")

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

### Graphiques thématiques
Chaque question possède son propre graphique. Les partis sont affichés en ordonnée et regroupés visuellement sous la modalité de réponse correspondante ; le répondant apparaît sur une ligne distincte.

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

