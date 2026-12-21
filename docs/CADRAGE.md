# Cadrage du projet — Telco Churn

## 1. Décision

Au début de chaque mois, identifier et classer les clients selon leur
probabilité de résilier leur contrat, afin de sélectionner les 200 clients
à contacter en priorité.

L'objectif est de prévenir leur départ tout en maintenant le niveau
de satisfaction de la clientèle.

## 2. Coût des erreurs

| Erreur | Conséquence |
| --- | --- |
| Faux positif | Coût inutile d'un appel et occupation d'une place dans la liste. |
| Faux négatif | Perte d'une occasion de fidéliser un client et risque de perte de revenus futurs. |

Le faux négatif est considéré comme potentiellement plus coûteux
que le faux positif.

## 3. Contrainte opérationnelle

- Maximum de **200 appels par mois**.
- Sélection des clients présentant les probabilités de départ les plus élevées.
- Maintien du niveau de satisfaction de la clientèle.

## 4. Référence (Baseline)

Mme Gagnon sélectionne actuellement en priorité les clients ayant
un contrat mois par mois.

Cette stratégie servira de référence. Si plus de 200 clients répondent
à ce critère, une sélection aléatoire reproductible sera réalisée
parmi eux.

## 5. Critères de réussite du projet

Le modèle sera considéré comme performant si, sur le jeu de test
indépendant, il permet d'identifier **au moins 20 % de clients partants
supplémentaires** par rapport à la stratégie de référence, pour un même
budget de 200 appels.

| Indicateur | Critère de réussite |
| --- | --- |
| Nombre de clients sélectionnés | 200 maximum |
| Lift@200 relatif à la référence | ≥ 1,2 |
| Precision@200 | Mesurée et comparée à la référence |
| Recall@200 | Mesuré et comparé à la référence |
| PR-AUC | Mesurée |
| Intervalle de confiance à 95 % | Estimé par bootstrap |

### Calcul du Lift@200

$$
Lift@200 = \frac{VP@200_{\text{modèle}}}{VP@200_{\text{référence}}}
$$

`VP` représente le nombre de vrais positifs parmi les clients sélectionnés.

Par exemple, si la référence identifie 80 vrais partants parmi les
200 clients sélectionnés, le modèle devra en identifier au moins 96.

## 6. Suivi après déploiement (hors périmètre du projet)

- Réduire de 20 % le nombre de départs par rapport au même mois
  de l'année précédente.
- Maintenir ou améliorer le niveau de satisfaction de la clientèle.

Ces indicateurs commerciaux seront mesurés en production, idéalement
à l'aide d'un groupe témoin.