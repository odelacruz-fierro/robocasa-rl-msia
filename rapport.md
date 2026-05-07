## 4) Pick and Place TQC 

Pour cette tâche, nous avons choisi de modifier la condition de succès de PickPlaceCounterToCabinet qui consistait à l'origine à déplacer une pomme depuis le comptoir de la cuisine vers une étagère. Il nous a en effet semblé peu approprié de placer un fruit directement dans un meuble. Nous nous sommes donc donné pour but de déposer la pomme dans le saladier. Pour cela, nous avons défini une méthode _apple_in_bowl qui détecte que la pomme est bien positionnée dans le saladier. 

## Méthode utilisée

Nous avons ensuite décidé d'explorer un second algorithme ainsi que de nouvelles fonctions de reward. Cette seconde approche pour le pick and place s'appuie sur une autre méthode off-policy, TQC, qui n'est autre qu'une variante de SAC.

## Pourquoi cette méthode/stratégie?

Il nous est assez vite apparu qu'avec SAC, le critic avait parfois tendance à surestimer les valeurs, mettant parfois la convergence des entraînements en péril. En effet, le critic en SAC renvoie une unique estimation de la valeur sous forme de scalaire. TQC se base sur un ensemble de critiques qui renvoient chacun n_quantiles valeurs, soit des "quantiles appris". On se retrouve donc avec une distribution au lieu d'un seul scalaire pour la valeur, distribution dont on tronque les valeurs extrêmes pour limiter les risques de surestimation et ainsi stabiliser l'entraînement.

## Fonction de récompense

La fonction de récompense est dense et décomposée en plusieurs composantes correspondant aux sous-tâches du pick-and-place : l'approche, la saisie, le transport, le relâchement et le maintien dans le bol.

On définit d'abord les variables communes :

```
d_reach = ‖p_gripper − p_obj‖          # distance main↔objet (3D)
d_xy    = ‖p_obj[:2] − p_bowl[:2]‖     # distance horizontale objet↔bol

z_gain  = max(0, z_obj − z_obj_init)   # hauteur levée depuis position initiale
z_cap   = min(z_gain, 0.2)             # plafonnée à 0.2 m

v_diff  = ‖v_hand − v_obj‖             # différence de vitesse main↔objet
grasp_score = exp(−10·d_reach) · exp(−1.5·v_diff)

decay_start = 250   (sur H = 500 steps)
decay = 1.0                                          si t < decay_start
decay = 0.5 · (1 + cos(π · (t − 250) / 250))        sinon
```

### Approche (r_reach)

```
r_reach = α_reach · exp(−2.5 · d_reach) · decay        α_reach = 2.0
```

### Saisie (r_grasp)

Pour détecter la saisie, nous combinons deux conditions : la pince et la pomme doivent avoir une position et une vélocité similaires, et la pomme doit être en mouvement ou surrélevée. Cette deuxième condition permet d'éviter le cas où le robot s'approcherait de la pomme sans vraiment la saisir tout en accumulant des récompenses malgré tout.

```
vel_diff: float = float(np.linalg.norm(hand_vel - obj_vel))
grasp: float    = float(np.exp(-10.0 * dist_gripper_obj) * np.exp(-1.5 * vel_diff))
grasped: bool   = grasp > 0.7
```

Le booléen "grasped" est obtenu de façon "douce" lorsque grasp dépasse un certain seuil. Ce dernier revêt une importance particulière pour le bon déroulement de l'entraînement : un seuil trop faible ne garantit pas une saisie correcte tandis qu'un seuil trop élevé a tendance à rendre la reward trop sparse et poser des problèmes de convergence.

```
r_grasp = α_grasp · grasp_score · decay  if grasped     α_grasp = 4.0
```

### Levée et transport (r_place)

```
r_place = α_place · exp(−d_xy) · tanh(6·z_cap) · exp(−max(0, z_gain−0.2)·5) · decay
        α_place = 15.0
```

Ce terme combine trois incitations. exp(−d_xy) crée un gradient horizontal vers le bol, actif dès que l'objet est soulevé. tanh(6·z_cap) incite à soulever l'objet, nul au sol et saturant à environ 0.83 pour une levée de 0.2 m. Le dernier terme pénalise les levées trop hautes : on récompense la levée jusqu'à la hauteur du bord du bol mais pas au-delà, ce qui crée un sweet spot à exactement 0.2 m.

### Relâchement implicite (décroissance cosinus)

Il n'y a pas de signal r_release explicite. La pression vers le relâchement est portée par la décroissance cosinus : à partir du step 250, decay passe de 1.0 à 0.0 sur les 250 steps restants. En fin d'épisode, r_reach, r_grasp et r_place valent quasi-zéro — maintenir la prise au-dessus du bol cesse d'être rentable. Seuls r_in_bowl et r_success, conditionnés à un dépôt propre, conservent leur valeur intacte.

### Maintien dans le bol (r_in_bowl, r_success)

```
in_bowl_released = apple_in_bowl AND was_lifted AND NOT robot_contacts_apple AND NOT arm_contacts_bowl

r_in_bowl = α_bowl · steps_released_in_bowl     (triangulaire, max N=15)     α_bowl = 20.0
r_success = 100     (one-shot, déclenché à steps_released_in_bowl = 15)
```

La condition in_bowl_released exige un dépôt propre : la pomme doit être dans le bol, avoir été préalablement levée, et le robot ne doit ni toucher la pomme ni le bol. r_in_bowl s'accumule triangulairement (step 1 → +20, step 2 → +40, ..., step 15 → +300), ce qui pousse le robot à maintenir la pose plutôt que juste poser et repartir. r_success vaut 100 et n'est déclenché qu'une seule fois, c'est davantage un marqueur de fin d'épisode qu'une vraie récompense.

### Pénalités

```
r_bowl   = −0.3·‖v_bowl‖·decay − 0.5·𝟙[contact_bol]·decay − 1.0·𝟙[bol tombé]
r_smooth = −0.15 · ‖a‖² · decay
r_jerk   = −0.10 · ‖Δa‖² · decay
```

Ces termes découragent les contacts violents avec le bol et les actions de grande amplitude. Ils sont modulés par decay (sauf la pénalité de chute du bol) pour éviter que le robot ne devienne immobile pendant la phase de relâchement.

```
R = r_reach + r_grasp + r_place + r_in_bowl + r_success + r_bowl + r_smooth + r_jerk
```

### Calibration

Les coefficients utilisés sont les suivants : reach_mult = 2.0, grasp_mult = 4.0, place_mult = 15.0, in_bowl_mult = 20.0, success_bonus = 100. Les signaux reach, grasp et place sont modulés par decay ; r_in_bowl et r_success ne le sont pas car ils n'interviennent qu'après le relâchement, en dehors de la fenêtre de décroissance.

### Curriculum (optionnel)

Il est possible d'activer un curriculum via le flag --curriculum, qui interpole linéairement grasp_mult de 4.0 à 6.0 et place_mult de 5.0 à 10.0 sur les 4 premiers millions de steps. L'idée est qu'en début d'entraînement le buffer ne contient pas encore de transitions de placement, donc amplifier place_mult trop tôt ne sert à rien. On attend que la saisie soit stabilisée avant de monter la pression sur le transport.

> `Implementation details`

### Hyperparamètres TQC

Les principaux paramètres utilisés sont : 5 critiques distributional avec 25 quantiles chacun, un buffer de replay de 500 000 transitions, batch size de 256, learning rate constant à 3×10⁻⁴, 4 gradient steps par collecte, tau = 0.003 pour le soft update, gamma = 0.995, et entropie automatique initialisée à 0.1.

La troncature des quantiles hauts (top_quantiles_to_drop_per_net = 2) est le mécanisme central de TQC : en ignorant les quantiles optimistes, le critic sous-estime légèrement les valeurs, ce qui stabilise l'apprentissage. Nous avons augmenté gamma à 0.995 (au lieu de 0.99) pour allonger l'horizon effectif du critic et mieux valoriser les récompenses tardives comme r_in_bowl et r_success. Le buffer est réduit à 500 000 pour accélérer la rotation des transitions et favoriser les mises à jour sur des expériences récentes. Le learning rate est maintenu constant car la décroissance testée dans des versions antérieures n'a pas montré de bénéfice.


> `Résultats: scores + graphes`

Les vidéos fournies correspondent à une version plus ancienne de notre modèle utilisé en mode curriculum. 
Malgré des premiers succès, il a été difficile d'entraîner notre robot pour réaliser la tâche de pick en place de façon répétable. En effet, les quelques succès capturés en vidéo correspondent à des évaluations menées juste après qu'un succès ait été détecté pendant l'entraînement. Pour autant, les succès sont rares lorsque l'on lance le script d'évaluation manuellement car les checkpoints disponibles sont limités, et la policy n'est pas encore assez bonne à ce stade.
Voici des graphiques qui montrent le déroulement de l'entraînement pour notre dernière version: 

> `Problèmes rencontrés`

### 1. Reward hacking

Le principal risque du dense reward shaping est que l'agent apprend à maximiser une composante isolément plutôt que de progresser dans la chaîne complète.

Un premier problème observé est l'approche sans saisie : r_reach saturait rapidement (~50k steps) mais le robot restait collé à l'objet sans fermer la pince, car la gate de mouvement était trop stricte (la pomme devait bouger à v_obj > 0.05 m/s pour valider la saisie). Le robot avait donc trouvé un optimum local en frôlant la pomme sans jamais progresser.

Un second problème, plus difficile à résoudre, est le hover au-dessus du saladier. Une fois que le robot avait appris à saisir la pomme et à la placer au-dessus du bol, il profitait des signaux denses pour rester en place et accumuler des récompenses sans rien faire. La solution retenue est la décroissance cosinus : à partir du step 250, tous les signaux denses s'annulent progressivement. En fin d'épisode, maintenir la prise au-dessus du bol ne rapporte plus rien.

### 2. Catastrophic forgetting

Une autre difficulté a été le catastrophic forgetting. Après avoir énormément progressé dans sa tâche, le robot semble soudainement oublier comment réaliser les actions même les plus basiques, comme reach par exemple. Nous avons identifié plusieurs facteurs pouvant expliquer ce comportement. Par exemple, le fait d'accumuler des trop grosses rewards semble déstabiliser le critique à cause de la variance des retours. Cela produit des erreurs qui peuvent s'accuumuler et causer la divergence du critique.
Il semblerait que de jouer sur le paramètre gamma ait une influence sur les erreurs du critique, ce qui semble assez logique étant donné que ce paramètre contrôle l'influence des rewards futurs.
Un autre paramtère important est le ratio entre train_freq et gradients_steps. Si l'on ne fait pas assez de gradient steps le buffer est trop vite renouveler, ce qui peut induire un shift de distributions car l'agent n'a pas été mis à jour assez vite. À l'inverse, un gradient_steps trop important rend l'entrainement instable. De même, la taille du buffer a un impact sur les potentiels shifts de distributions.
Nous avons aussi réduit le paramètre tau afin que le target soit mis à jour de façon plus douce, là-aussi pour stabiliser l'entraînement.
Enfin, les paramètres d'entropy ont un impact significatif. Nous utilisions un ent_coeff fixe à 0.1 au début, mais cela n'est vraiment pas viable car il faut que l'entropy baisse au fur et à mesure que l'agent apprend sa tâche. Nous vons finalement utilé target_entropy à auto et ent_coeff à auto_0.1 pour ces raisons.

> `Conclusion + Points d'amélioration`

Nous ne sommes pas parvenus à stabiliser un modèle réussi à réaliser la tâche de façon fiable, mais les différentes tentatives furent très formatrices. Pour améliorer notre solution, il faudrait essayer d'utiliser des paramètres encore plus conservateurs, mais tenter de lancer un entraînement sur un nombre extrêmement important de steps.

