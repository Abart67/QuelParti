# -*- coding: utf-8 -*-
"""
Cartographie politique : application Streamlit (conçue d'abord pour le mobile).

Fichiers de données attendus dans le même dossier que app.py :
  - positions_partis.csv        codage des 13 partis sur les 15 questions (lettres A à E)
  - matrice_distances.csv       distances de Manhattan entre partis (15 questions)
  - classes_partis.csv          famille politique de chaque parti (CAH réalisée en amont)
  - scores_normalises_axes.csv  scores des partis sur les 5 axes (échelle 1 à 5)
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

st.set_page_config(
    page_title="Cartographie politique",
    page_icon="⚖️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).parent

# ------------------------------------------------------------
# Partis, couleurs, axes
# ------------------------------------------------------------
ABBR = {
    "Lutte ouvrière": "LO",
    "La France insoumise": "LFI",
    "Parti communiste français": "PCF",
    "Les Écologistes": "ECO",
    "Place publique": "PP",
    "La France Humaniste": "LFH",
    "Renaissance": "REN",
    "Horizons": "HOR",
    "Les Républicains": "LR",
    "Nouvelle Énergie": "NE",
    "Debout la France": "DLF",
    "Rassemblement National": "RN",
    "Reconquête": "REC",
}
NAMES = {v: k for k, v in ABBR.items()}

COLORS = {
    "LO": "#7f1d1d", "LFI": "#dc2626", "PCF": "#c2410c", "ECO": "#16a34a",
    "PP": "#0d9488", "LFH": "#0891b2", "REN": "#d97706", "HOR": "#2563eb",
    "LR": "#1e3a8a", "NE": "#7c3aed", "DLF": "#475569", "RN": "#1e293b",
    "REC": "#64748b",
}
VOUS_COLOR = "#e11d74"

# Les 15 questions sont regroupées en 5 axes (thèmes). Le score d'un axe est la moyenne
# des codes des questions qui le composent, ramenés sur une échelle de 1 à 5.
AXES = [
    {"id": "eco", "theme": "Économie et Social", "csv": "Économie et Social", "questions": [1, 2, 3, 4],
     "gauche": "Rupture avec le capitalisme", "droite": "Libéralisme économique",
     "tend_bas": "redistributive", "tend_haut": "libérale"},
    {"id": "soc", "theme": "Sociétal et Culturel", "csv": "Sociétal et Culturel", "questions": [5, 6, 7, 8],
     "gauche": "Transformation sociale", "droite": "Normes traditionnelles",
     "tend_bas": "progressiste", "tend_haut": "conservatrice"},
    {"id": "ecol", "theme": "Écologie", "csv": "Écologie", "questions": [9],
     "gauche": "Bifurcation écologique", "droite": "Allègement des normes",
     "tend_bas": "écologiste", "tend_haut": "productiviste"},
    {"id": "reg", "theme": "Régalien", "csv": "Régalien", "questions": [10, 11, 12, 15],
     "gauche": "Prévention et contre-pouvoirs", "droite": "Fermeté et autorité",
     "tend_bas": "préventive", "tend_haut": "sécuritaire"},
    {"id": "int", "theme": "International", "csv": "International", "questions": [13, 14],
     "gauche": "Souverainisme, non-alignement", "droite": "Alliances et intégration",
     "tend_bas": "souverainiste", "tend_haut": "intégrationniste"},
]
THEME_OF_Q = {f"Q{n}": a["theme"] for a in AXES for n in a["questions"]}

PAGES = ["Accueil", "Questionnaire", "Résultats", "Profil des partis", "Méthodologie"]

# Intitulés abrégés des questions (tableau comparatif de la page d'un parti).
SHORT_Q = {
    "Q1": "Fiscalité", "Q2": "Capitalisme", "Q3": "Services publics", "Q4": "Droit du travail",
    "Q5": "Minorités et normes", "Q6": "Immigration", "Q7": "Audiovisuel public", "Q8": "Culture",
    "Q9": "Transition écologique", "Q10": "Politique pénale", "Q11": "Justice", "Q12": "Sécurité",
    "Q13": "Défense", "Q14": "Union européenne", "Q15": "Institutions",
}

QUESTIONS = [
 {
  "code": "Q1",
  "titre": "Fiscalité des hauts revenus et des patrimoines",
  "question": "Quelle orientation la politique fiscale devrait-elle privilégier concernant les hauts revenus, les grandes fortunes et les patrimoines importants ?",
  "modalites": {
   "A": [
    "Rupture avec l'accumulation capitaliste",
    "remettre en cause la concentration des grandes fortunes par des taux confiscatoires sur les très hauts revenus et héritages, voire par l'expropriation des grands groupes privés."
   ],
   "B": [
    "Taxation renforcée du capital et des héritages",
    "rétablir un impôt sur la fortune élargi (incluant le patrimoine financier), aligner la fiscalité du capital sur celle du travail et renforcer les droits de succession sur les gros patrimoines."
   ],
   "C": [
    "Contribution ciblée des hauts revenus sans hausse générale",
    "instaurer une contribution exceptionnelle sur les très hauts revenus et supprimer les niches fiscales les plus avantageuses, tout en préservant l'attractivité fiscale pour l'investissement productif."
   ],
   "D": [
    "Stabilité sur le patrimoine et baisse des impôts de production",
    "ne créer aucun nouvel impôt sur les ménages ou le patrimoine (maintien de la flat tax et de l'IFI en l'état) afin de concentrer les baisses d'impôts sur les entreprises et le travail."
   ],
   "E": [
    "Allègement généralisé de la fiscalité",
    "supprimer l'impôt sur la fortune immobilière (IFI), réduire fortement les droits de succession et baisser l'imposition des revenus du capital et des hauts revenus pour encourager l'épargne et la transmission."
   ]
  }
 },
 {
  "code": "Q2",
  "titre": "Capitalisme et propriété des secteurs stratégiques",
  "question": "Quel doit être le rôle de l'État vis-à-vis des entreprises dans les secteurs stratégiques (énergie, transports, banques, industrie) ?",
  "modalites": {
   "A": [
    "Socialisation des moyens de production",
    "exproprier les grands groupes privés et transférer la propriété des secteurs clés à la collectivité, sous le contrôle démocratique des travailleurs."
   ],
   "B": [
    "Nationalisations et pôles publics",
    "étendre le secteur public en nationalisant des entreprises stratégiques (énergie, autoroutes, banques, médicament) pour les soustraire à la logique du profit privé."
   ],
   "C": [
    "État stratège et planification mixte",
    "conserver une économie de marché tout en pilotant les secteurs stratégiques par des participations publiques majoritaires, des fonds souverains et une politique industrielle ciblée."
   ],
   "D": [
    "Patriotisme économique et souveraineté nationale",
    "défendre l'entreprise privée tout en protégeant les intérêts nationaux face à la concurrence étrangère (commande publique réservée aux entreprises françaises, blocage des rachats étrangers, monopole public limité aux infrastructures vitales)."
   ],
   "E": [
    "Primauté du marché et désengagement de l'État",
    "limiter l'État à ses fonctions régaliennes, privilégier la libre concurrence et réduire les participations publiques au capital des entreprises dans les secteurs concurrentiels."
   ]
  }
 },
 {
  "code": "Q3",
  "titre": "Services publics, dépenses publiques et dette",
  "question": "Quel modèle de services publics et de financement de l'action publique faudrait-il privilégier ?",
  "modalites": {
   "A": [
    "Extension collectiviste du secteur public",
    "étendre massivement les services publics et les soustraire aux règles budgétaires marchandes, dans le cadre d'une réorganisation globale de l'économie gérée collectivement par les travailleurs."
   ],
   "B": [
    "Relance massive des services publics",
    "augmenter fortement les dépenses publiques, les effectifs de fonctionnaires et les prestations sociales par une hausse importante des prélèvements obligatoires, quitte à creuser temporairement le déficit et à s'affranchir des règles budgétaires européennes."
   ],
   "C": [
    "Investissement social ciblé et sérieux budgétaire",
    "renforcer les services publics essentiels (santé, éducation, transition écologique) en ciblant la fiscalité sur les très hauts patrimoines et les niches fiscales, tout en maîtrisant la dette nationale et en respectant le cadre budgétaire européen."
   ],
   "D": [
    "Maîtrise de la dépense et État recentré",
    "stabiliser puis réduire la dette sans augmenter les impôts, en contenant la masse salariale publique, en supprimant des agences et dépenses jugées secondaires et en concentrant les moyens sur le régalien, la santé et l'école."
   ],
   "E": [
    "Désengagement de l'État et recours au secteur privé",
    "diminuer drastiquement les dépenses publiques et les prélèvements obligatoires en transférant de nombreuses missions (audiovisuel, opérateurs publics, gestion de certains services) au secteur privé et à l'initiative locale."
   ]
  }
 },
 {
  "code": "Q4",
  "titre": "Droit du travail et protection des salariés",
  "question": "Quelle place le droit du travail devrait-il accorder à la protection des salariés et à la liberté de gestion des entreprises ?",
  "modalites": {
   "A": [
    "Pouvoir des travailleurs",
    "transformer les rapports de production en donnant aux salariés un pouvoir décisionnel majeur sur les entreprises, jusqu'à remettre en cause le pouvoir patronal et les licenciements."
   ],
   "B": [
    "Protection renforcée",
    "renforcer les garanties collectives, les droits syndicaux, les protections contre les licenciements et le pouvoir de négociation des salariés."
   ],
   "C": [
    "Protection négociée",
    "conserver un socle de protections nationales solides, mais autoriser des adaptations (horaires, organisation) uniquement si les syndicats de l'entreprise donnent leur accord."
   ],
   "D": [
    "Flexibilité négociée et simplification des règles",
    "privilégier les accords d'entreprise, simplifier les procédures de licenciement économique, assouplir l'organisation du temps de travail et inciter à la reprise d'emploi (réforme de l'assurance chômage)."
   ],
   "E": [
    "Déréglementation",
    "alléger drastiquement le Code du travail, supprimer les seuils sociaux et la durée légale des 35 heures, et laisser l'employeur et le salarié négocier librement le contrat et le temps de travail."
   ]
  }
 },
 {
  "code": "Q5",
  "titre": "Droits des minorités et normes sociales",
  "question": "Quelle approche devrait guider les politiques publiques concernant les droits des minorités et l'évolution des normes sociales ?",
  "modalites": {
   "A": [
    "Transformation sociale et lutte contre les rapports de domination",
    "faire de la lutte contre les discriminations et les inégalités structurelles une priorité, en reconnaissant l'existence de groupes sociaux minorisés."
   ],
   "B": [
    "Extension des droits individuels",
    "renforcer les droits des minorités et les protections contre les discriminations, en privilégiant l'autonomie individuelle."
   ],
   "C": [
    "Égalité républicaine",
    "lutter contre les discriminations en assurant l'égalité formelle devant le droit, sans reconnaître de discriminations structurelles."
   ],
   "D": [
    "Primauté du cadre culturel dominant",
    "défendre les normes sociales établies, la laïcité et l'assimilation, tout en maintenant les droits individuels garantis par la loi."
   ],
   "E": [
    "Défense des normes traditionnelles",
    "assurer la continuité des normes culturelles, familiales et sociales dominantes, et limiter ou s'opposer aux évolutions législatives qui les remettent en cause."
   ]
  }
 },
 {
  "code": "Q6",
  "titre": "Immigration et droits des étrangers",
  "question": "Quelle politique migratoire la France devrait-elle adopter, notamment concernant l'accueil des personnes étrangères et leurs droits sociaux et politiques ?",
  "modalites": {
   "A": [
    "Libre circulation, régularisation et égalité des droits",
    "faciliter l'accès légal au territoire, régulariser l'ensemble des travailleurs sans-papiers, accorder le droit de vote aux élections locales et garantir l'égalité complète des droits sociaux sans condition de nationalité."
   ],
   "B": [
    "Accueil digne, intégration renforcée et régularisations ciblées",
    "garantir le droit d'asile et l'Aide médicale d'État (AME), régulariser les travailleurs des métiers en tension et investir massivement dans l'apprentissage du français et l'insertion sociale et professionnelle."
   ],
   "C": [
    "Immigration de travail régulée et exigence d'intégration",
    "ajuster l'immigration légale aux besoins économiques du pays, conditionner les titres de séjour à la réussite d'un examen de langue et au respect des principes républicains, et exécuter systématiquement les obligations de quitter le territoire (OQTF)."
   ],
   "D": [
    "Réduction drastique des flux et délai de carence pour les aides",
    "fixer des plafonds d'entrée très bas au Parlement, suspendre ou restreindre fortement le regroupement familial, supprimer l'automaticité du droit du sol et imposer cinq ans de résidence régulière avant tout accès aux prestations sociales non contributives."
   ],
   "E": [
    "Priorité nationale constitutionnelle et immigration zéro",
    "réserver les aides sociales, les logements sociaux et certains emplois aux seuls citoyens français, supprimer le droit du sol, le regroupement familial et l'AME, et inscrire la primauté du droit national par référendum."
   ]
  }
 },
 {
  "code": "Q7",
  "titre": "Financement de l'audiovisuel public",
  "question": "Quel modèle de financement et d'organisation faudrait-il privilégier pour l'audiovisuel public ?",
  "modalites": {
   "A": [
    "Service public renforcé et sans publicité",
    "augmenter les moyens de l'audiovisuel public, supprimer toute publicité commerciale pour garantir son indépendance éditoriale et en faire le pilier central de l'information et de la création."
   ],
   "B": [
    "Financement public garanti et pluriannuel",
    "préserver un audiovisuel public fort et indépendant en inscrivant ses ressources dans une loi pluriannuelle (ou une contribution publique affectée), à l'abri des coupes budgétaires annuelles du gouvernement."
   ],
   "C": [
    "Rationalisation et modèle mixte",
    "maîtriser la dépense publique en rapprochant les sociétés de l'audiovisuel public (holding commune, mutualisation) et en développant les recettes commerciales et partenariats privés."
   ],
   "D": [
    "Privatisation totale ou partielle",
    "transférer tout ou partie de l'audiovisuel public (chaînes de télévision et stations de radio nationales) au secteur privé pour réduire la dépense publique."
   ]
  }
 },
 {
  "code": "Q8",
  "titre": "Financement public de la création culturelle et patrimoine",
  "question": "Selon quels principes les financements publics destinés à la création culturelle devraient-ils être attribués ?",
  "modalites": {
   "A": [
    "Démocratisation culturelle et création indépendante",
    "augmenter les budgets publics pour garantir l'accès de tous à la culture (gratuité, éducation populaire, territoires ruraux et quartiers populaires) et soutenir les artistes émergents, l'intermittence et les structures indépendantes."
   ],
   "B": [
    "Équilibre entre création contemporaine et rayonnement",
    "répartir les financements publics entre le soutien à la création artistique, les grandes institutions culturelles, la préservation du patrimoine et le rayonnement culturel et francophone à l'étranger."
   ],
   "C": [
    "Priorité au patrimoine national et fin de l'art subventionné",
    "recentrer les fonds publics exclusivement sur la sauvegarde du patrimoine historique, les monuments et l'identité française, tout en supprimant les subventions à la création contemporaine et en privatisant l'audiovisuel public."
   ],
   "D": [
    "Désengagement budgétaire et mécénat privé",
    "réduire globalement les dépenses publiques culturelles pour alléger les impôts, encourager le mécénat privé et laisser le public et le marché soutenir la création plutôt que l'État."
   ]
  }
 },
 {
  "code": "Q9",
  "titre": "Transition écologique et transformation du système productif",
  "question": "Quelle transformation de l'économie et des modes de vie la transition écologique devrait-elle impliquer ?",
  "modalites": {
   "A": [
    "Bifurcation écologique planifiée et sobriété",
    "sortir du productivisme par une planification écologique publique, réduire la consommation d'énergie et de ressources, transformer en profondeur les modes de vie et privilégier les énergies renouvelables."
   ],
   "B": [
    "Transition écologique régulée et investissements verts",
    "imposer des règles environnementales strictes (fiscalité verte, éco-conditionnalité des aides) et investir massivement dans les infrastructures durables tout en conservant l'économie de marché et un mix énergétique équilibré."
   ],
   "C": [
    "Décarbonation par l'innovation et le nucléaire",
    "miser sur le progrès technologique, la relance du nucléaire et les investissements industriels pour décarboner l'économie sans imposer de décroissance ni de nouvelles contraintes réglementaires."
   ],
   "D": [
    "Priorité au pouvoir d'achat et à la souveraineté énergétique",
    "relancer le nucléaire, stopper le développement des énergies intermittentes (éolien) et abroger les mesures jugées punitives (zones à faibles émissions, interdictions immobilières ou automobiles) au nom du pouvoir d'achat et de la production nationale."
   ],
   "E": [
    "Liberté économique et allègement des normes environnementales",
    "supprimer les contraintes écologiques réglementaires qui freinent la croissance et la compétitivité des entreprises, et faire confiance au marché, à l'innovation privée et à la responsabilité individuelle."
   ]
  }
 },
 {
  "code": "Q10",
  "titre": "Politique pénale et incarcération",
  "question": "Quelle orientation devrait guider la politique pénale et la réponse de la justice aux infractions ?",
  "modalites": {
   "A": [
    "Remise en cause du système carcéral et action sociale",
    "réduire drastiquement le recours à la prison, considérée comme un outil répressif inégalitaire, et agir en priorité sur les causes sociales et économiques de la délinquance (logement, emploi, éducation)."
   ],
   "B": [
    "Priorité aux alternatives à la prison et régulation carcérale",
    "développer les peines alternatives (travaux d'intérêt général, justice restaurative), supprimer les courtes peines fermes et instaurer un mécanisme limitant le nombre de détenus plutôt que de construire de nouvelles prisons."
   ],
   "C": [
    "Exécution effective des peines et dignité carcérale",
    "donner à la justice les moyens humains et matériels d'exécuter rapidement les peines prononcées tout en rénovant les prisons et en renforçant les parcours de réinsertion pour éviter la récidive."
   ],
   "D": [
    "Fermeté ciblée et construction de places de prison",
    "accroître les capacités carcérales, supprimer les réductions de peine automatiques et durcir les sanctions pour les récidivistes et les violences contre les personnes, tout en laissant au juge la liberté d'adapter la peine."
   ],
   "E": [
    "Peines planchers généralisées et majorité pénale abaissée",
    "imposer des peines minimales automatiques (peines planchers) dès la première récidive, abaisser la majorité pénale à 15 ou 16 ans, supprimer les aménagements de peine et lancer un plan massif de construction de prisons."
   ]
  }
 },
 {
  "code": "Q11",
  "titre": "Indépendance de la justice",
  "question": "Quelle place devrait être accordée à l'indépendance des magistrats dans la définition et la conduite de la politique pénale ?",
  "modalites": {
   "A": [
    "Indépendance complète de la justice (siège et parquet)",
    "couper tout lien hiérarchique entre le gouvernement et les procureurs (nomination sur avis conforme du Conseil supérieur de la magistrature) afin que la justice agisse sans aucune intervention du pouvoir exécutif."
   ],
   "B": [
    "Équilibre actuel entre juges indépendants et politique pénale nationale",
    "garantir l'indépendance des juges dans leurs jugements et interdire toute intervention du gouvernement dans des dossiers particuliers, tout en laissant au ministre de la Justice le soin de fixer les grandes priorités pénales du pays."
   ],
   "C": [
    "Autorité renforcée du gouvernement sur les poursuites",
    "permettre au ministre de la Justice de donner des instructions directes aux procureurs dans les affaires sensibles, renforcer la responsabilité disciplinaire des magistrats et encadrer leur droit syndical."
   ],
   "D": [
    "Primauté du pouvoir politique et du peuple sur les juges",
    "limiter le pouvoir du Conseil constitutionnel et des juges lorsqu'ils bloquent des lois ou des décisions gouvernementales, et permettre au référendum de passer outre les blocages juridiques."
   ]
  }
 },
 {
  "code": "Q12",
  "titre": "Sécurité, police et surveillance",
  "question": "Quels pouvoirs et quelles missions devraient être confiés aux forces de l'ordre pour assurer la sécurité publique ?",
  "modalites": {
   "A": [
    "Prévention, désarmement partiel et contrôle citoyen",
    "privilégier la médiation et la police de proximité, instaurer un récépissé de contrôle d'identité, remplacer l'IGPN par un organisme indépendant, dissoudre certaines unités d'intervention (BAC, BRAV-M) et interdire la vidéosurveillance algorithmique."
   ],
   "B": [
    "Police de proximité et renforcement des effectifs de terrain",
    "rétablir une police de proximité ancrée dans les quartiers et augmenter les effectifs et les moyens matériels des forces de l'ordre, tout en encadrant strictement la vidéosurveillance pour protéger les libertés publiques."
   ],
   "C": [
    "Modernisation opérationnelle dans le cadre juridique actuel",
    "augmenter les effectifs, développer la vidéoprotection classique et renforcer les moyens d'enquête numérique et judiciaire, tout en maintenant le contrôle du juge et les garanties de l'État de droit."
   ],
   "D": [
    "Extension des pouvoirs administratifs et surveillance technologique",
    "autoriser la reconnaissance faciale et la vidéosurveillance par intelligence artificielle, élargir les pouvoirs des polices municipales et permettre des mesures administratives renforcées (perquisitions, assignations) face à la criminalité organisée."
   ],
   "E": [
    "Présomption de légitime défense et doctrine de fermeté absolue",
    "instaurer une présomption de légitime défense pour les forces de l'ordre, élargir leurs conditions d'usage des armes, généraliser la surveillance biométrique et autoriser l'appui de l'armée dans les zones sensibles."
   ]
  }
 },
 {
  "code": "Q13",
  "titre": "Politique de défense et alliances militaires",
  "question": "Quelle orientation générale la France devrait-elle privilégier en matière de défense et d'engagement dans les alliances militaires ?",
  "modalites": {
   "A": [
    "Défense populaire, pacifisme et non-alignement",
    "privilégier la paix, le désarmement et la résolution diplomatique des conflits, en refusant les alliances militaires et les logiques de blocs, notamment par une sortie de l'OTAN."
   ],
   "B": [
    "Défense indépendante et non-alignement stratégique",
    "maintenir une capacité de défense nationale autonome, sortir du commandement intégré de l'OTAN, voire de l'Alliance atlantique, et refuser tout alignement militaire sur les grandes puissances."
   ],
   "C": [
    "Autonomie stratégique et coopération européenne",
    "maintenir une défense nationale forte et indépendante, rester membre de l'OTAN sans alignement automatique sur ses orientations militaires et développer prioritairement une coopération européenne en matière de défense."
   ],
   "D": [
    "Défense nationale et alliances occidentales",
    "renforcer les capacités militaires françaises, maintenir pleinement la participation de la France à l'OTAN et consolider les alliances militaires occidentales, en développant la coopération stratégique et les capacités d'intervention communes."
   ]
  }
 },
 {
  "code": "Q14",
  "titre": "Union européenne et souveraineté nationale",
  "question": "Quelle évolution la France devrait-elle défendre concernant le partage des compétences entre l'Union européenne et les États membres ?",
  "modalites": {
   "A": [
    "Rupture avec les traités et désobéissance européenne",
    "s'affranchir unilatéralement des règles européennes (budgétaires, commerciales ou de concurrence) qui bloquent les choix nationaux, récupérer les leviers économiques et monétaires, voire sortir des traités en cas de blocage."
   ],
   "B": [
    "Europe des nations et primauté du droit national",
    "rester dans l'Union européenne et la zone euro, mais stopper tout nouveau transfert de souveraineté, rétablir la supériorité du droit français sur le droit européen et recentrer l'UE sur la coopération entre États."
   ],
   "C": [
    "Réorientation stratégique par la coopération européenne",
    "maintenir le cadre institutionnel actuel tout en orientant l'action de l'UE vers la protection commerciale, la réindustrialisation et des projets communs ciblés (défense, énergie), sans saut fédéral."
   ],
   "D": [
    "Intégration fédérale et souveraineté européenne",
    "approfondir l'intégration politique, budgétaire et démocratique de l'UE en renforçant les pouvoirs du Parlement européen, en généralisant le vote à la majorité qualifiée (fin du droit de veto) et en créant des ressources et emprunts communs."
   ]
  }
 },
 {
  "code": "Q15",
  "titre": "Institutions, démocratie et exercice du pouvoir",
  "question": "Quelle évolution des institutions de la Ve République faudrait-il privilégier pour améliorer le fonctionnement démocratique ?",
  "modalites": {
   "A": [
    "Rupture constituante",
    "réduire fortement les pouvoirs du président par un changement de régime ou une VIe République parlementaire. Instauration d’un référendum révocatoire des élus."
   ],
   "B": [
    "Démocratisation de la Ve République",
    "conserver le cadre général des institutions tout en rééquilibrant les pouvoirs vers le Parlement (suppression ou limitation stricte du 49.3, introduction de la proportionnelle) et en développant les conventions citoyennes."
   ],
   "C": [
    "Stabilité de la Ve République et réformes ciblées",
    "préserver l'équilibre actuel des institutions autour d'un exécutif stable, en se limitant à des ajustements ponctuels (simplification administrative, décentralisation ou dose limitée de proportionnelle) sans bouleversement constitutionnel."
   ],
   "D": [
    "Renforcement de l'exécutif",
    "affirmer l'autorité du pouvoir exécutif en réduisant le nombre de parlementaires, en limitant les contre-pouvoirs qui freinent l'action publique et en recourant directement au référendum présidentiel pour trancher les grandes orientations nationales."
   ]
  }
 }
]

QCODES = [q["code"] for q in QUESTIONS]
NMOD = np.array([len(q["modalites"]) for q in QUESTIONS], dtype=float)
DMAX = float((NMOD - 1).sum())  # écart maximal possible entre deux profils (54 avec ce questionnaire)


# ------------------------------------------------------------
# Chargement des données
# ------------------------------------------------------------
def read_csv_any(path, **kw):
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin-1", **kw)


def to_sigle(label):
    label = str(label).strip()
    m = re.search(r"\(([^)]+)\)\s*$", label)
    if m and m.group(1).strip() in NAMES:
        return m.group(1).strip()
    if label in NAMES:
        return label
    if label in ABBR:
        return ABBR[label]
    return label


def parse_code(value):
    """Convertit un code (lettre A à E, « B/C », ou nombre) en nombre ; NaN si absent."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper().replace(",", ".")
    m = re.fullmatch(r"([A-E])(?:\s*[/-]\s*([A-E]))?", s)
    if m:
        a = ord(m.group(1)) - 64
        b = ord(m.group(2)) - 64 if m.group(2) else a
        return (a + b) / 2
    try:
        return float(s)
    except ValueError:
        return np.nan


@st.cache_data(show_spinner=False)
def load_data():
    mat = read_csv_any(ROOT / "matrice_distances.csv", sep=",", decimal=",", index_col=0)
    mat.index = [to_sigle(i) for i in mat.index]
    mat.columns = [to_sigle(c) for c in mat.columns]
    mat = mat.loc[mat.index, mat.index].astype(float)

    cl = read_csv_any(ROOT / "classes_partis.csv")
    cl["sigle"] = cl.iloc[:, 0].map(to_sigle)
    classes = cl.set_index("sigle").iloc[:, -1].reindex(mat.index)

    ax = read_csv_any(ROOT / "scores_normalises_axes.csv", sep=",", decimal=",", index_col=0)
    ax.index = [to_sigle(i) for i in ax.index]
    axes = pd.DataFrame(index=mat.index)
    for a in AXES:
        axes[a["id"]] = ax[a["csv"]].astype(float).reindex(mat.index)

    positions = None
    for name in ("positions_partis.csv", "positions_references.csv"):
        path = ROOT / name
        if path.exists():
            raw = read_csv_any(path, index_col=0)
            raw.index = [to_sigle(i) for i in raw.index]
            raw.columns = [f"Q{re.sub(r'[^0-9]', '', str(c))}" for c in raw.columns]
            if all(c in raw.columns for c in QCODES):
                positions = raw[QCODES].apply(lambda col: col.map(parse_code)).reindex(mat.index)
                break
    return mat, classes, axes, positions


MATRIX, CLASSES, AXES_PARTIS, POSITIONS = load_data()
PARTY_ORDER = list(MATRIX.index)
FAMILIES = list(dict.fromkeys(CLASSES.tolist()))


# ------------------------------------------------------------
# Calculs
# ------------------------------------------------------------
def code_of(letter):
    return ord(letter) - 64


def normalise(code, k):
    """Ramène un code (1 à k) sur l'échelle 1 à 5 des axes."""
    return 1 + (code - 1) * 4 / (k - 1)


def compute_results(answers):
    r = np.array([code_of(answers[c]) for c in QCODES], dtype=float)
    rows = []
    for sig in PARTY_ORDER:
        p = POSITIONS.loc[sig].to_numpy(dtype=float)
        ok = ~np.isnan(p)
        d = float(np.abs(r[ok] - p[ok]).sum())
        dmax = float((NMOD[ok] - 1).sum())
        rows.append({"sigle": sig, "distance": d, "proximite": int(round(100 * (1 - d / dmax)))})
    prox = pd.DataFrame(rows).set_index("sigle")

    # Classification du répondant : lien complet = plus grande distance aux membres de la famille.
    fam_dist = {f: float(prox.loc[CLASSES[CLASSES == f].index, "distance"].max()) for f in FAMILIES}
    family = min(fam_dist, key=fam_dist.get)

    axes_vous = {}
    for a in AXES:
        vals = [normalise(r[n - 1], NMOD[n - 1]) for n in a["questions"]]
        axes_vous[a["id"]] = float(np.mean(vals))
    return {"prox": prox, "family": family, "fam_dist": fam_dist, "axes_vous": axes_vous}


def check_consistency():
    """Écart maximal entre les distances recalculées à partir du codage et matrice_distances.csv."""
    P = POSITIONS.to_numpy(dtype=float)
    D = np.array([[np.nansum(np.abs(P[i] - P[j])) for j in range(len(P))] for i in range(len(P))])
    return float(np.abs(D - MATRIX.to_numpy()).max())


@st.cache_data(show_spinner=False)
def cah_average():
    Z = linkage(squareform(MATRIX.to_numpy(), checks=False), method="average")
    return Z


def eta_squared(values, groups):
    values = pd.Series(values, dtype=float)
    grand = values.mean()
    ss_tot = ((values - grand) ** 2).sum()
    if ss_tot == 0:
        return np.nan
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for _, g in values.groupby(groups))
    return float(ss_between / ss_tot)


def vtests():
    N = len(POSITIONS)
    fam = CLASSES.reindex(POSITIONS.index)
    rows = []
    for q in QUESTIONS:
        mods = np.floor(POSITIONS[q["code"]] + 0.5)
        for m, (letter, (titre, _)) in enumerate(q["modalites"].items(), start=1):
            in_m = mods == m
            n_m = int(in_m.sum())
            if n_m in (0, N):
                continue
            p = n_m / N
            for f in FAMILIES:
                mask = fam == f
                n_f = int(mask.sum())
                var = n_f * p * (1 - p) * (N - n_f) / (N - 1)
                if var <= 0:
                    continue
                v = (int((in_m & mask).sum()) - n_f * p) / np.sqrt(var)
                rows.append({
                    "Famille": f, "Thème": THEME_OF_Q[q["code"]], "Question": q["titre"],
                    "Modalité": f"{letter} — {titre}", "V-test": round(float(v), 2),
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Styles (mobile d'abord)
# ------------------------------------------------------------
CSS = """
<style>
.block-container{max-width:640px;padding:1.2rem 1rem 3rem;}
h1{font-size:1.7rem !important;line-height:1.2 !important;}
.subtitle{color:#5a6275;font-size:.95rem;margin-top:-.6rem;margin-bottom:1.1rem;}
.family-card{background:#eefaf2;border:1px solid #ccebd7;border-radius:14px;padding:14px 16px;margin-bottom:1.2rem;}
.family-kicker{font-size:.72rem;font-weight:700;letter-spacing:.06em;color:#166534;text-transform:uppercase;margin-bottom:4px;}
.family-name{font-size:1.35rem;font-weight:800;color:#14532d;margin-bottom:6px;}
.family-desc{font-size:.9rem;line-height:1.45;color:#243b2e;margin:0;}
.kpi-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-bottom:1rem;}
.kpi-card{background:#fff;border:1px solid #e5e8f0;border-radius:12px;padding:10px;}
.kpi-top{display:flex;align-items:center;gap:6px;margin-bottom:4px;flex-wrap:wrap;}
.kpi-pill{display:inline-flex;align-items:center;justify-content:center;min-width:28px;height:22px;padding:0 7px;border-radius:999px;color:#fff;font-size:.72rem;font-weight:700;}
.kpi-score{font-size:1.1rem;font-weight:800;color:#111827;}
.kpi-label{font-size:.72rem;color:#6b7280;line-height:1.25;}
.st-key-quiz [data-testid="stRadio"] label{border:1px solid #e5e8f0;border-radius:12px;padding:10px 12px;margin-bottom:8px;width:100%;background:#fff;color:#111827;}
.st-key-quiz [data-testid="stRadio"] label p{color:#111827;font-size:.92rem;line-height:1.4;}
.st-key-quiz [data-testid="stRadio"] label:has(input:checked){border-color:#e11d74;background:#fdf2f8;}
.st-key-quiz_nav [data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;gap:.5rem !important;}
.st-key-quiz_nav [data-testid="stColumn"],.st-key-quiz_nav [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important;width:auto !important;}
.family-pills{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:8px 0 0;}
.family-pills-label{font-size:.85rem;color:#243b2e;margin-right:2px;}
.family-tend{font-size:.9rem;color:#14532d;margin:8px 0 0;}
.pc-vous{background:#e11d74 url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='white'%3E%3Ccircle cx='12' cy='8' r='4.2'/%3E%3Cpath d='M4 21c0-4.4 3.6-7.5 8-7.5s8 3.1 8 7.5z'/%3E%3C/svg%3E") center/14px 14px no-repeat;}
.pc-axis{background:#fff;border:1px solid #e5e8f0;border-radius:12px;padding:12px;margin-bottom:12px;color:#111827;}
.pc-axis-title{font-size:14px;font-weight:700;margin-bottom:6px;}
.pc-axis-row{display:grid;grid-template-columns:auto minmax(0,1fr) auto;grid-template-areas:"l s r";align-items:center;gap:8px;}
.pc-pole{font-size:11px;color:#5a6275;line-height:1.25;max-width:92px;}
.pc-pole.l{grid-area:l;} .pc-pole.r{grid-area:r;text-align:right;}
.pc-stage{grid-area:s;position:relative;margin:0 24px;}
.pc-track{position:relative;height:6px;border-radius:999px;background:#dce2ec;}
.pc-dot{position:absolute;top:50%;height:22px;padding:0 7px;box-sizing:border-box;border-radius:999px;border:2px solid #fff;color:#fff;font-size:11px;font-weight:700;line-height:1;display:inline-flex;align-items:center;justify-content:center;transform:translate(-50%,-50%);box-shadow:0 2px 5px rgba(0,0,0,.18);white-space:nowrap;}
.pc-dot.pc-vous{z-index:5;width:30px;padding:0;}
.pc-detail{margin-top:8px;font-size:12px;color:#374151;}
.pc-detail summary{cursor:pointer;color:#5a6275;}
.pc-items{display:flex;flex-wrap:wrap;gap:6px 10px;margin-top:8px;}
.pc-item{display:inline-flex;align-items:center;gap:4px;font-size:12px;}
.pc-chip{display:inline-flex;align-items:center;justify-content:center;min-width:28px;height:20px;padding:0 6px;border-radius:999px;color:#fff;font-size:11px;font-weight:700;}
.pc-chip.pc-vous{width:30px;padding:0;}
@media (max-width:479px){
  .pc-axis-row{grid-template-columns:1fr 1fr;grid-template-areas:"s s" "l r";row-gap:4px;}
  .pc-pole{max-width:none;}
  .pc-stage{margin:0 26px;}
}
.pc-bars{background:#fff;border:1px solid #e5e8f0;border-radius:12px;padding:6px 12px;color:#111827;}
.pc-bar-row{display:grid;grid-template-columns:46px minmax(0,1fr) 48px;align-items:center;gap:10px;padding:7px 0;}
.pc-bar-row + .pc-bar-row{border-top:1px solid #f0f2f7;}
.pc-bar-row .kpi-pill{width:100%;}
.pc-bar-name{font-size:12px;color:#374151;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-bottom:3px;}
.pc-bar-track{height:10px;border-radius:999px;background:#eef1f6;overflow:hidden;}
.pc-bar-fill{height:100%;border-radius:999px;}
.pc-bar-val{font-size:14px;font-weight:800;text-align:right;}
.legend-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px 16px;margin-bottom:.5rem;}
.legend-item{display:flex;align-items:center;gap:10px;font-size:.92rem;}
.legend-item .kpi-pill{min-width:46px;}
@media (max-width:768px){.st-key-vtest_block{display:none !important;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

if POSITIONS is None:
    st.title("Données manquantes")
    st.error(
        "Le fichier **positions_partis.csv** (codage des 13 partis sur les 15 questions, lettres A à E) "
        "est introuvable dans le dossier de l'application. Voir le README pour son format."
    )
    st.stop()


# ------------------------------------------------------------
# État de session et callbacks
# ------------------------------------------------------------
def init_state():
    ss = st.session_state
    ss.setdefault("nav", "Accueil")
    ss.setdefault("answers", {})
    ss.setdefault("q_idx", 0)
    ss.setdefault("validated", False)
    ss.setdefault("results", None)
    ss.setdefault("warn", False)
    ss.setdefault("scroll_top", False)
    ss.setdefault("scroll_n", 0)
    ss.setdefault("profile_party", PARTY_ORDER[0])
    ss.setdefault("profile_q", 0)


init_state()


def flag_scroll():
    st.session_state.scroll_top = True


def goto(page):
    st.session_state.nav = page
    st.session_state.scroll_top = True


def save_answer(code):
    st.session_state.answers[code] = st.session_state[f"w_{code}"]
    st.session_state.warn = False


def next_q():
    ss = st.session_state
    if QCODES[ss.q_idx] not in ss.answers:
        ss.warn = True
        return
    ss.warn = False
    ss.q_idx += 1
    ss.scroll_top = True


def prev_q():
    st.session_state.warn = False
    st.session_state.q_idx = max(0, st.session_state.q_idx - 1)
    st.session_state.scroll_top = True


def validate():
    ss = st.session_state
    if not all(c in ss.answers for c in QCODES):
        ss.warn = True
        return
    ss.results = compute_results(ss.answers)
    ss.validated = True
    ss.warn = False
    goto("Résultats")


def reset_quiz():
    ss = st.session_state
    for c in QCODES:
        ss.pop(f"w_{c}", None)
    ss.answers = {}
    ss.q_idx = 0
    ss.validated = False
    ss.results = None
    ss.warn = False
    goto("Questionnaire")


def open_profile():
    ss = st.session_state
    if ss.get("explore_sel"):
        ss.profile_party = ss.explore_sel
        ss.profile_q = 0
        ss.explore_sel = None
        goto("Profil des partis")


def reset_profile_q():
    st.session_state.profile_q = 0


def profile_next():
    st.session_state.profile_q = min(len(QUESTIONS) - 1, st.session_state.profile_q + 1)
    st.session_state.scroll_top = True


def profile_prev():
    st.session_state.profile_q = max(0, st.session_state.profile_q - 1)
    st.session_state.scroll_top = True


def option_label(letter, titre, texte):
    return f"**{letter} — {titre}** : {texte}" if texte else f"**{letter} — {titre}**"



def embed_html(html, height):
    """Affiche du HTML/JS dans une iframe (components.html, ou st.iframe si components.html a disparu)."""
    try:
        components.html(html, height=height, scrolling=False)
    except (AttributeError, TypeError):
        st.iframe(html, height=height if height == 0 else "content")


def scroll_to_top():
    st.session_state.scroll_n += 1
    embed_html(
        """<script>
        (function(){
          var doc = window.parent.document;
          function go(){
            ['[data-testid="stMain"]','section.main','[data-testid="stAppViewContainer"]','.main'].forEach(function(s){
              var el = doc.querySelector(s);
              if (el) { el.scrollTop = 0; if (el.scrollTo) el.scrollTo({top: 0}); }
            });
            window.parent.scrollTo(0, 0);
          }
          go(); setTimeout(go, 100); setTimeout(go, 350); setTimeout(go, 800);
        })();
        </script><!-- %d -->""" % st.session_state.scroll_n,
        0,
    )


# ------------------------------------------------------------
# Composants visuels (HTML/JS dans des iframes : pas de zoom ni de déplacement)
# ------------------------------------------------------------
AXIS_TRACK_W = 240.0  # largeur de piste supposée (px), prudente, pour décider de l'empilement
AXIS_STEP = 26        # décalage vertical (px) d'un niveau d'empilement


def _fmt(v):
    return f"{v:.1f}".replace(".", ",")


def pill(sig):
    return f'<span class="kpi-pill" style="background:{COLORS[sig]}" title="{NAMES[sig]}">{sig}</span>'


def axes_html(sigles, vous=None):
    """Axes thématiques en HTML natif (pas d'iframe : la hauteur suit le contenu, rien ne se superpose)."""
    cards = []
    for a in AXES:
        pts = []
        if vous is not None:
            pts.append({"sigle": None, "nom": "Vous", "score": float(vous[a["id"]]), "w": 30})
        for s in sigles:
            pts.append({"sigle": s, "nom": NAMES[s], "score": float(AXES_PARTIS.loc[s, a["id"]]),
                        "w": 18 + 7.4 * len(s)})
        placed, dots, up, down = [], [], 0, 0
        for p in pts:  # « Vous » est placé en premier : il reste sur l'axe
            pct = (p["score"] - 1) / 4 * 100
            x = pct / 100 * AXIS_TRACK_W
            level = 0
            while any(o["level"] == level and abs(o["x"] - x) < (o["w"] + p["w"]) / 2 + 3 for o in placed):
                level += 1
            placed.append({"x": x, "w": p["w"], "level": level})
            off = 0
            if level:
                rank = (level + 1) // 2
                if level % 2:
                    up, off = max(up, rank), -rank * AXIS_STEP
                else:
                    down, off = max(down, rank), rank * AXIS_STEP
            title = f'{p["nom"]} : {_fmt(p["score"])} / 5'
            if p["sigle"] is None:
                dots.append(f'<span class="pc-dot pc-vous" style="left:{pct:.2f}%;margin-top:{off}px" title="{title}"></span>')
            else:
                dots.append(f'<span class="pc-dot" style="left:{pct:.2f}%;margin-top:{off}px;'
                            f'background:{COLORS[p["sigle"]]}" title="{title}">{p["sigle"]}</span>')

        def chip(p):
            if p["sigle"] is None:
                return '<span class="pc-chip pc-vous"></span>'
            return f'<span class="pc-chip" style="background:{COLORS[p["sigle"]]}">{p["sigle"]}</span>'

        detail = "".join(f'<span class="pc-item">{chip(p)}<b>{_fmt(p["score"])}</b></span>'
                         for p in sorted(pts, key=lambda p: p["score"]))
        cards.append(
            '<div class="pc-axis">'
            f'<div class="pc-axis-title">{a["theme"]}</div>'
            '<div class="pc-axis-row">'
            f'<div class="pc-pole l">{a["gauche"]}</div>'
            f'<div class="pc-stage" style="padding:{14 + up * AXIS_STEP}px 0 {14 + down * AXIS_STEP}px">'
            f'<div class="pc-track">{"".join(dots)}</div></div>'
            f'<div class="pc-pole r">{a["droite"]}</div></div>'
            f'<details class="pc-detail"><summary>Détail des scores (de 1 à 5)</summary>'
            f'<div class="pc-items">{detail}</div></details>'
            '</div>'
        )
    return "".join(cards)


def show_axes(sigles, vous=None):
    st.markdown(axes_html(sigles, vous), unsafe_allow_html=True)


def bars_html(prox):
    """Classement de proximité en barres horizontales, du plus proche au moins proche."""
    order = prox.assign(i=range(len(prox))).sort_values(["distance", "i"]).index
    rows = "".join(
        f'<div class="pc-bar-row">{pill(s)}<div><div class="pc-bar-name">{NAMES[s]}</div>'
        f'<div class="pc-bar-track"><div class="pc-bar-fill" '
        f'style="width:{int(prox.loc[s, "proximite"])}%;background:{COLORS[s]}"></div></div></div>'
        f'<div class="pc-bar-val">{int(prox.loc[s, "proximite"])} %</div></div>'
        for s in order
    )
    return f'<div class="pc-bars">{rows}</div>'


def tendances(scores, family, exclude=None):
    """Axes sur lesquels `scores` dépasse le plus haut (ou passe sous le plus bas) score de la famille."""
    members = [s for s in CLASSES[CLASSES == family].index if s != exclude]
    out = []
    if not members:
        return out
    for a in AXES:
        vals = AXES_PARTIS.loc[members, a["id"]]
        v = float(scores[a["id"]])
        if v > vals.max() + 1e-9:
            out.append(a["tend_haut"])
        elif v < vals.min() - 1e-9:
            out.append(a["tend_bas"])
    return out


def family_card_html(kicker, family, intro, tend):
    members = CLASSES[CLASSES == family].index
    html = (f'<div class="family-card"><div class="family-kicker">{kicker}</div>'
            f'<div class="family-name">{family} 🧭</div><p class="family-desc">{intro}</p>'
            f'<div class="family-pills"><span class="family-pills-label">Partis de la famille :</span>'
            f'{"".join(pill(s) for s in members)}</div>')
    if tend:
        html += f'<p class="family-tend"><b>Au sein de votre famille, vous êtes plutôt :</b> : {", ".join(tend)}</p>'
    return html + "</div>"


def code_label(v):
    if pd.isna(v):
        return "—"
    if abs(v - round(v)) < 1e-9:
        return chr(64 + int(round(v)))
    return f"{chr(64 + int(np.floor(v)))}/{chr(64 + int(np.ceil(v)))}"


def kpi_cards(prox, n=3):
    top = prox.sort_values("distance").head(n)
    cards = "".join(
        f'<div class="kpi-card" title="{NAMES[s]}"><div class="kpi-top">'
        f'<span class="kpi-pill" style="background:{COLORS[s]}">{s}</span>'
        f'<span class="kpi-score">{int(r.proximite)} %</span></div>'
        f'<div class="kpi-label">Proximité (Manhattan)</div></div>'
        for s, r in top.iterrows()
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------
# Pages
# ------------------------------------------------------------
def page_questionnaire():
    ss = st.session_state
    n = len(QUESTIONS)
    if ss.validated:
        st.title("Questionnaire validé")
        st.success("Vos réponses ont été validées.")
        st.button("Voir mes résultats", type="primary", width="stretch", on_click=goto, args=("Résultats",))
        st.button("Recommencer le questionnaire", width="stretch", on_click=reset_quiz)
        return

    i = ss.q_idx
    if i == 0:
        st.title("Quel est votre positionnement politique ?")
        st.write(f"Répondez à ces {n} questions pour découvrir les partis dont les positions se rapprochent le plus des vôtres.")
        st.info("Il n'y a pas de bonne ou de mauvaise réponse. Choisissez la proposition la plus proche de votre opinion.")

    if i >= n:  # écran de validation finale
        st.progress(1.0, text=f"{n} questions sur {n}")
        st.subheader("Valider vos réponses")
        missing = [c for c in QCODES if c not in ss.answers]
        if missing:
            st.warning("Il reste des questions sans réponse : " + ", ".join(missing) + ".")
        else:
            st.write("Vous avez répondu aux {} questions. Une fois vos réponses validées, vos résultats s'affichent.".format(n))
            st.warning("Souhaitez-vous valider définitivement vos réponses ?")
        with st.container(key="quiz_nav"):
            c1, c2 = st.columns(2)
            c1.button("← Revenir", width="stretch", on_click=prev_q, key="btn_back")
            c2.button("Valider", type="primary", width="stretch", on_click=validate,
                      disabled=bool(missing), key="btn_validate")
        return

    q = QUESTIONS[i]
    code = q["code"]
    st.progress(i / n, text=f"Question {i + 1} sur {n}")
    with st.container(key="quiz"):
        st.markdown(f"### {i + 1}. {q['titre']}")
        st.write(q["question"])
        if f"w_{code}" not in ss and code in ss.answers:
            ss[f"w_{code}"] = ss.answers[code]
        st.radio(
            "Votre position", list(q["modalites"]), index=None, key=f"w_{code}",
            format_func=lambda l, q=q: option_label(l, *q["modalites"][l]),
            on_change=save_answer, args=(code,), label_visibility="collapsed",
        )
    if ss.warn:
        st.warning("Merci de sélectionner une réponse pour passer à la question suivante.")
    with st.container(key="quiz_nav"):
        c1, c2 = st.columns(2)
        c1.button("← Précédente", width="stretch", disabled=(i == 0), on_click=prev_q, key="btn_prev")
        c2.button("Suivante →" if i < n - 1 else "Terminer", type="primary", width="stretch",
                  on_click=next_q, key="btn_next")


def page_home():
    st.title("Cartographie politique")
    st.write(f"Répondez à {len(QUESTIONS)} questions pour situer vos opinions par rapport à {len(PARTY_ORDER)} partis : "
             "votre famille politique, les partis les plus proches de vous et votre position sur 5 grands thèmes.")
    st.info("**Navigation** : touchez l'icône **»** (chevron) en haut à gauche de l'écran pour ouvrir la barre "
            "latérale et passer d'une page à l'autre.")
    st.button("Commencer le questionnaire", type="primary", width="stretch", on_click=goto,
              args=("Questionnaire",), key="btn_start")
    st.subheader("Les partis et leurs abréviations")
    items = "".join(f'<div class="legend-item">{pill(s)}<span>{NAMES[s]}</span></div>' for s in PARTY_ORDER)
    st.markdown(f'<div class="legend-grid">{items}</div>', unsafe_allow_html=True)
    st.caption("Ce test est indicatif : il mesure une proximité d'opinions, il ne prédit pas un vote.")


def page_results():
    ss = st.session_state
    if not ss.validated or ss.results is None:
        st.title("Vos résultats")
        st.warning("Vous n'avez pas encore validé le questionnaire.")
        st.button("Répondre au questionnaire", type="primary", width="stretch", on_click=goto, args=("Questionnaire",))
        return
    res = ss.results
    prox = res["prox"]
    st.title("Votre profil politique")
    st.markdown('<div class="subtitle">Résultats de votre test de positionnement</div>', unsafe_allow_html=True)

    fam = res["family"]
    st.markdown(
        family_card_html("Votre famille politique", fam,
                         f"Vos réponses vous rapprochent de la famille « {fam} ».",
                         tendances(res["axes_vous"], fam)),
        unsafe_allow_html=True,
    )
    st.subheader("Partis les plus proches")
    kpi_cards(prox)

    tab_axes, tab_prox = st.tabs(["Axes par thème", "Toutes les proximités"])
    with tab_axes:
        show_axes(PARTY_ORDER, vous=res["axes_vous"])
    with tab_prox:
        st.caption("Du parti le plus proche au moins proche (indice de proximité, de 0 à 100 %).")
        st.markdown(bars_html(prox), unsafe_allow_html=True)

    st.divider()
    st.subheader("Explorer une référence")
    st.write("Sélectionnez un parti pour ouvrir sa page de profil détaillée.")
    st.selectbox("Parti", PARTY_ORDER, index=None, key="explore_sel", placeholder="Choisir un parti…",
                 format_func=lambda s: f"{NAMES[s]} ({s})", on_change=open_profile, label_visibility="collapsed")
    st.button("Refaire le questionnaire", width="stretch", on_click=reset_quiz)


def page_profile():
    ss = st.session_state
    st.title("Profil des partis")
    st.selectbox("Choisir un parti", PARTY_ORDER, key="profile_party", on_change=reset_profile_q,
                 format_func=lambda s: f"{NAMES[s]} ({s})")
    sig = ss.profile_party
    fam = CLASSES[sig]
    st.markdown(
        family_card_html("Famille politique du parti", fam, f"{NAMES[sig]} fait partie de la famille « {fam} ».",
                         tendances(AXES_PARTIS.loc[sig], fam, exclude=sig)),
        unsafe_allow_html=True,
    )
    has_res = ss.validated and ss.results is not None
    if has_res:
        st.markdown(f"Proximité avec vous : **{int(ss.results['prox'].loc[sig, 'proximite'])} %**")
    with st.expander("Position du parti sur les 5 axes"):
        show_axes([sig], vous=ss.results["axes_vous"] if has_res else None)
    with st.expander("Tableau comparatif des positions par question"):
        comp = pd.DataFrame({
            "Question": [SHORT_Q[c] for c in QCODES],
            NAMES[sig]: [code_label(POSITIONS.loc[sig, c]) for c in QCODES],
            "Vous": [ss.answers.get(c, "—") if has_res else "—" for c in QCODES],
        })
        st.table(comp.set_index("Question"))

    n = len(QUESTIONS)
    i = ss.profile_q
    q = QUESTIONS[i]
    code = q["code"]
    value = POSITIONS.loc[sig, code]
    st.progress((i + 1) / n, text=f"Question {i + 1} sur {n}")
    with st.container(key="quiz"):
        st.markdown(f"### {i + 1}. {q['titre']}")
        st.write(q["question"])
        if pd.isna(value):
            st.info("Position de ce parti non renseignée pour cette question.")
        else:
            letter = chr(64 + int(np.floor(value + 0.5)))
            key = f"p_{sig}_{code}"
            if key not in ss:
                ss[key] = letter
            st.radio("Position du parti", list(q["modalites"]), index=None, key=key, disabled=True,
                     format_func=lambda l, q=q: option_label(l, *q["modalites"][l]), label_visibility="collapsed")
            if abs(value - round(value)) > 1e-9:
                lo, hi = chr(64 + int(np.floor(value))), chr(64 + int(np.ceil(value)))
                st.caption(f"Position intermédiaire entre {lo} et {hi}.")
    if has_res and ss.answers.get(code):
        st.caption(f"Votre réponse : {ss.answers[code]}")
    with st.container(key="quiz_nav"):
        c1, c2 = st.columns(2)
        c1.button("← Précédente", width="stretch", disabled=(i == 0), on_click=profile_prev, key="pf_prev")
        c2.button("Suivante →", type="primary", width="stretch", disabled=(i == n - 1),
                  on_click=profile_next, key="pf_next")


def plotly_static(fig, height):
    """Interactivité de survol uniquement : ni zoom, ni déplacement, ni barre d'outils."""
    fig.update_layout(dragmode=False, height=height, margin=dict(l=40, r=10, t=30, b=10),
                      plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    st.plotly_chart(fig, width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "showTips": False})


def page_methodology():
    st.title("Méthodologie et limites")

    st.subheader("Indice de proximité du répondant avec les partis")
    st.markdown(
        f"""
Chaque réponse (lettre A à E) est codée de 1 à 5 (de 1 à 4 pour les questions à quatre modalités).
La proximité entre le répondant $x$ et un parti $p$ repose sur la distance de Manhattan, calculée sur
les {len(QUESTIONS)} questions, comme dans `matrice_distances.csv` :

$$d(x,p)=\\sum_{{q}}|x_q-p_q| \\qquad \\text{{indice}} = 100\\times\\left(1-\\frac{{d(x,p)}}{{d_{{max}}}}\\right)$$

avec $d_{{max}}={int(DMAX)}$, l'écart maximal possible avec ce questionnaire. L'indice est un score descriptif de
proximité, pas une probabilité de vote ou d'adhésion.
"""
    )

    st.subheader("Classement de proximité")
    st.write("L'onglet « Toutes les proximités » affiche l'indice de proximité avec chacun des partis, en barres "
             "horizontales, du plus proche au moins proche (de 0 à 100 %).")

    st.subheader("Familles de références")
    st.write("Les familles de partis ont été établies en amont par classification ascendante hiérarchique sur la "
             "matrice des distances (lien moyen) ; le dendrogramme ci-dessous illustre cette classification et les "
             "familles retenues sont celles du fichier classes_partis.csv. Le répondant est ensuite rattaché à la famille la plus "
             "proche selon le **lien complet** : la distance du répondant à une famille est sa distance au parti "
             "le plus éloigné de cette famille, et la famille retenue est celle pour laquelle cette distance est minimale.")
    Z = cah_average()
    ddata = dendrogram(Z, no_plot=True)
    fig = go.Figure()
    for xs, ys in zip(ddata["icoord"], ddata["dcoord"]):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#64748b", width=2),
                                 showlegend=False, hovertemplate="Distance : %{y:.1f}<extra></extra>"))
    leaves = [PARTY_ORDER[k] for k in ddata["leaves"]]
    fig.update_layout(title=dict(text="Classification des partis (lien moyen)", font=dict(size=14)))
    fig.update_xaxes(tickmode="array", tickvals=[5 + 10 * k for k in range(len(leaves))], ticktext=leaves,
                     tickangle=-90, tickfont=dict(size=11), showgrid=False)
    fig.update_yaxes(title_text="Distance")
    plotly_static(fig, 380)
    fam_df = pd.DataFrame({"Famille": FAMILIES,
                           "Partis": [", ".join(CLASSES[CLASSES == f].index) for f in FAMILIES]})
    st.dataframe(fam_df, hide_index=True, width="stretch")

    st.subheader("Tendance")
    st.write("La tendance signale un thème sur lequel le répondant (ou un parti, comparé aux autres partis de sa "
             "famille) a un score plus élevé que tous les partis de la famille, ou plus bas que tous. Elle indique "
             "alors dans quelle direction il se démarque de sa famille.")

    st.subheader("Thèmes qui distinguent les familles")
    eta = pd.DataFrame({
        "Thème": [a["theme"] for a in AXES],
        "η²": [round(eta_squared(AXES_PARTIS[a["id"]], CLASSES.reindex(AXES_PARTIS.index)), 3) for a in AXES],
    }).sort_values("η²", ascending=False)
    st.markdown("**Pouvoir discriminant des thèmes (η²)**")
    st.dataframe(eta, hide_index=True, width="stretch")
    st.caption("η² mesure la part de la variance des scores d'un thème qui s'explique par l'appartenance à une famille "
               "(0 : aucun pouvoir discriminant ; 1 : discrimination parfaite).")
    with st.expander("Détail par question"):
        eq = pd.DataFrame({
            "Question": [q["titre"] for q in QUESTIONS],
            "η²": [round(eta_squared(POSITIONS[q["code"]], CLASSES.reindex(POSITIONS.index)), 3) for q in QUESTIONS],
        }).sort_values("η²", ascending=False)
        st.dataframe(eq, hide_index=True, width="stretch")

    # Tableau large : masqué sur mobile par le CSS (classe st-key-vtest_block).
    with st.container(key="vtest_block"):
        vdf = vtests()
        st.markdown("**Modalités surreprésentées ou sous-représentées (V-tests)**")
        shown = vdf[vdf["V-test"].abs() >= 1.96].copy()
        shown["abs"] = shown["V-test"].abs()
        shown = shown.sort_values(["Famille", "abs"], ascending=[True, False]).drop(columns="abs")
        st.dataframe(shown, hide_index=True, width="stretch")
        st.caption("Seuls les écarts dont |V| ≥ 1,96 sont affichés. Les familles étant petites (2 à 3 partis) et "
                   "construites à partir des mêmes positions, les V-tests sont indicatifs : ils décrivent les profils "
                   "sans constituer une inférence statistique.")

    st.subheader("Limites")
    st.markdown(
        """
- Les réponses sont ordinales ; la distance de Manhattan les traite comme des valeurs numériques à intervalles égaux.
- Le codage des partis est une interprétation de leurs programmes et déclarations, qui évoluent.
- Les questions à quatre modalités pèsent moins dans la distance que celles à cinq modalités.
- Les familles sont petites et la classification du répondant est descriptive : elle ne prédit pas un vote.
- Les scores par axe sont des moyennes de questions de nature différente.
"""
    )
    if st.query_params.get("debug") == "1":
        st.caption(f"Contrôle : écart max entre distances recalculées et matrice = {check_consistency():.2f}")


# ------------------------------------------------------------
# Navigation
# ------------------------------------------------------------
with st.sidebar:
    st.title("⚖️ Cartographie politique")
    st.radio("Navigation", PAGES, key="nav", on_change=flag_scroll)
    st.caption("Votre positionnement face à 13 partis politiques.")

{"Accueil": page_home, "Questionnaire": page_questionnaire, "Résultats": page_results,
 "Profil des partis": page_profile, "Méthodologie": page_methodology}[st.session_state.nav]()

if st.session_state.scroll_top:
    scroll_to_top()
    st.session_state.scroll_top = False
