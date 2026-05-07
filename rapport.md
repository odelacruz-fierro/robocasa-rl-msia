# Projet RoboCasa

Le présent rapport présente les travaux effectués dans le cadre du projet RoboCase du module IA705 - Apprentissage pour la robotique .

## Objectif
Utiliser le framework [RoboCasa](https://robocasa.ai/) pour accomplir une [tâche atomique](https://robocasa.ai/docs/build/html/tasks/atomic_tasks.html).

## Synthèse du projet

Ce projet explore différentes approches d'apprentissage pour la robotique appliquées à des tâches atomiques au sein du framework RoboCasa. Les travaux se sont articulés autour de deux axes principaux : l'Apprentissage par Renforcement (RL) et l'Apprentissage par Imitation.

Dans un premier temps, les algorithmes TQC (Truncated Quantile Critics) et SAC (Soft Actor-Critic) ont été implémentés pour les tâches de PressButton et Pick and Place. Ces expérimentations ont mis en évidence la complexité du reward shaping : bien que les fonctions de récompense denses permettent d'initier un apprentissage (approche de l'objet, alignement), elles confrontent l'agent à des optimums locaux (immobilisme, exploitation de récompenses intermédiaires) et à une instabilité (oubli catastrophique) qui freinent la généralisation.

Dans un second temps, une approche par Behavioral Cloning (BC) a été testée pour pallier ces difficultés. En utilisant les jeux de données de démonstration de RoboCasa, l'architecture SimpleBC2 (intégrant l'état proprioceptif et l'état des objets) a permis d'obtenir les résultats les plus probants, réussissant le transfert complet d'une pomme vers un placard. Ce projet démontre ainsi que si le RL offre une grande flexibilité théorique, l'imitation se révèle être un levier plus direct et efficace pour stabiliser des comportements complexes de manipulation d'objets, tout en soulignant les défis persistants liés à la généralisation sur des objets variés.

## 1) Tâche PressButton

### 1.1 Méthode utilisée (reward + algorithme)

La tâche atomique *"Microwave Press Button"* consiste à entraîner un agent à appuyer sur le bouton start d'un micro-onde. L'entrainement est réalisé avec l'algorithme Truncated Quantile Critics (TQC) combiné à une stratégie de reward shaping pour favoriser le bon alignement et éviter les comportements indésirables comme le reward hacking.

---

> `Choix de la méthode`

La cible est petite et localisée il faut donc un alignement précis,
le risque de reward haking est important car le robot peut rester proche sans toucher le bouton.
Une *** Reward *** comptabilisant seulement le succès ne permettrait pas d'avoir un bon apprentissage.
L'objectif du reward shaping est donc de :
- fournir un signal dense à chaque étape
- guider progressivement vers la solution
- contraindre géométriquement le comportement via le cône.
Le choix du TQC est motivé par :
- sa robustesse face aux récompenses bruitées ou mal calibrées
- sa capacité à limiter la surestimation des Q values
- sa bonne performance en contrôle continu

La TQC est une amélioration du SAC basée sur la distribution des Q-value.

---

> `Cadrage théorique`

La formule totale de la reward est définie ainsi :
$r = r_{reach} + r_{cone} + r_{success}$

Les distances utilisé pour calculer $r_{reach}$ et $r_{cone}$ sont :
- distance euclidienne : $d_{euc}$
$d_{euc}=||pos_{bouton}-pos{pince}||$

- distance axiale : $d_{ax}$
distance projetée sur l'axe d'approche a
$d_{ax}=v \cdot a$

Si $d_{ax}>0$, le bouton est devant la pince sinon derrière.

- distance radiale : $d_{rad}$
distance latérale par rapport à l'axe d'approche a
$d_{rad}=||v-d_{ax} \cdot a||$
On compare $d_{rad}<tan(\theta)d_{ax}$ pour savoir si la pince se trouve bien dans le cône d'approche.

Récompenses :
- $r_{reach}$ récompense le robot s'il rapproche la pince du bouton. En prenant la fonction exponentielle on obtient un signal dense et augmentant fortement près du bouton. Même si le robot est loin, il reçoit toujours un signal exploitable contrairement, par exemple, à une fonction tangente hyperbolique qui sature rapidement quand la distance augmente.

- $r_{cone}$ récompense le robot s'il est dans le cone d'approche.
$r_{cone} = 0.3 \cdot (1-r_{angle}) \cdot e^{-3d_{euc}}$

où $r_{angle}= \frac{d_{radiale}}{\max(\tan(\theta)\, d_{axiale}, \epsilon)}$

- $r_{success}$ recompense le fait d'allumer le micro-onde. Pour se faire on récupère le résultat de la methode ```_check_success``` de la classe ```MicrowavePressButton``` dans l'environnement de Robocasa.

---

> `Implémentation`

Les hyper-paramètres de l'agorithme TQC ont été réglés ainsi lors des premiers tests.

- learning_rate=2e-4,
- buffer_size=800_000,
- ent_coef="auto",
- target_entropy=-3,
- gradient_steps=4,
- learning_starts=10_000,
- tau=0.005,
- gamma=0.985,
- top_quantiles_to_drop_per_net=2,
- policy_kwargs=dict(n_quantiles=25,n_critics=2),
           
Afin de stabiliser l'apprentissage, le choix a été fait de fixer un learning rate de `2e-4`,
valeur volontairement faible pour limiter les oscillations de la critic loss observées lors des premiers tests.

Le buffer a été fixé à `1 000 000` transitions pour conserver une diversité suffisante de scénarios,
notamment ceux où le robot était proche du bouton (événements rares)
Un buffer trop petit surreprésenterait les trajectoires récentes et déstabiliserait l'apprentissage.

Le coefficient d'entropie est appris automatiquement avec une valeur initiale de `0.1`.
La `target_entropy` en 'auto' se calibre sur l'entropie cible pour poursuivre une explorations modérée évitant d'être ni trop aléatoire (l'agent ne convergerait pas),
ni trop déterministe (l'agent resterait bloqué dans un optimum local).
Cette valeur a été fixée manuellement après observation du comportement de l'agent.

`gradient_steps = 4` :

l'agent effectue une mise à jour après 4 steps de chaque environnement parallèle. Un seul gradient step par mise à jour permet d'éviter un overfit progressif de la critic.

`learning_starts = 10_000` :

l'apprentissage est retardé afin de pré-remplir le replay buffer. Cela garantit une diversité minimale des données dès la première mise à jour et évite des gradients trop importants.

`τ = 0.004` :

correspond au taux de mise à jour douce (*soft update*) entre le réseau principal
et le réseau cible, utilisé dans les algorithmes actor-critic comme SAC et TQC.
À chaque step, le réseau cible est mis à jour par interpolation :
$\theta_{cible} \leftarrow \tau\,\theta + (1-\tau)\,\theta_{cible}$
Cette transition progressive stabilise les cibles TD et évite la divergence des Q-values.

`gamma = 0.99` :

le facteur de discount est maintenu en deçà de $0.99$ afin de moins favoriser les récompenses futures, cette tâche reposant davantage sur des interactions locales que sur une planification à long terme.

`top_quantiles_to_drop_per_net = 2` :

 paramètre spécifique à l'algorithme TQC, on écarte les 2 quantiles les plus élevés de chaque réseau critic afin de réduire la surestimation des Q-values

`n_quantiles = 25`, `n_critics = 2` :

25 quantiles par réseau offrent une bonne approximation de la distribution des Q-values sans coût computationnel excessif. 2 critics permettent le *clipped double-Q*, mécanisme hérité de TD3 qui réduit l'overestimation en prenant le minimum des deux estimations.

### 1.2 Résultats

![exemples de courbe d'apprentissage](images/Graphs_press_button.png)

L’agent reste évolue en moyenne à $50 cm$ du bouton start
Les récompenses intermédiaires ($r_{reach}$ et $r_{cone}$) augmentent et se stabilisent (preuve d’un apprentissage initial efficace). Pics occasionnels de $r_{success}$ : L’agent touche parfois le bouton pendant l’entraînement (succès rares mais existants). Ces résultats n'ont pas pu être reproduit pendant l'évaluation ce qui suppose que la généralisation n'est pas suffisante.

> `Problèmes rencontrés`

1. Le signal de récompense lié à l’alignement dans le cône n’est pas suffisamment incitatif pour guider l’agent vers une approche parfaite.
la $r_{cone}$ a un poids trop faible par rapport à $r_{reach}$.
Le cône de $30°$ peut être trop large ou mal orienté, permettant à l’agent de recevoir $r_{cone}$ sans être parfaitement aligné pour appuyer.

2. La critic loss ne diverge pas mais l’agent n’atteint pas l’objectif final. Les récompenses intermédiaires dominent le signal d’apprentissage. Le manque de succès en évaluation suggère que la politique apprise ne généralise pas aux scénarios de test

3. Pendant les évaluations, l’agent exploite les récompenses intermédiaires ($r_{reach}$ et $r_{cone}$) pour maximiser son score sans atteindre le succès ($r_{success}$).
Dans la vidéo par exemple, il reste à $1 cm$ du bouton et évite de bouger davantage (risque de perdre ces récompenses).

<video width="512" height="512" controls>
  <source src="videos/PressButton.mp4" type="video/mp4">
</video>

### 1.3 Conclusion et perspectives

Le bilan de cette tâche montre que même pour une tâche "simple" le robot éprouve des difficultés d'apprentissage considérant l'ensemble des scenarios possibles. La généralisation est difficile, le robot exploite les récompenses intermédiaires.
Parfois l'alignement de l'articulation du poignet avec la pince n'est pas optimal. Une récompense pourrait être ajoutée pour l'inciter à presser le bouton avec la pince. Nous souhaitons cependant poursuivre nos expérimentations sur une tâche plus complexe de type pick and place comprenant plusieurs actions intermédiaires.

## 2) Tâche Pick and Place - Reward Shaping

### 2.1 Méthode utilisée (reward + algorithme)

Pour cette tâche de "pick and place", l'objectif a été d'utiliser une fonction de récompense unique pour toute la tâche, la plus dense possible avec un shaping sur la progression. Le robot est entrainé sur cette tâche avec un algorithme Soft-Actor Critic (SAC).

---

> `Choix de la méthode`

L'objectif de cette tâche est de généraliser sur un apprentissage plus complexe les travaux initiés dans la tâche précédente. Cette fois-ci, le robot doit apprendre plusieurs gestes concurrents, s'approcher de l'objet à saisir, le saisir correctement, le soulever et l'approcher de la cible avant de le lâcher. Dans la situation précédente, on ne distinguait que l'approche et l'appui sur le bouton. La fonction de récompense est conçue pour rendre chaque action "dense" pour que l'algorithme d'apprentissage puisse dégager un axe de progression, encouragé par le shaping de la fonction de récompense. L'intuition est qu'il arrivera à faire émerger la bonne direction pour chaque action. C'est ce point que l'on cherche à vérifier dans cette expérimentation.

---

> `Cadrage théorique`

La récompense complète est celle-ci :

$reward = r_{reach} + 3*\Delta d_r + 2*r_{grasp} + 3*r_{grasp}*r_{place} + 4*r_{grasp}*\Delta d_z + 5*r_{lift}*\Delta d_p + 10*success$

On peut distinguer les termes $r_x$, qui correspondent à une récompense dense fonction de la distance et les termes $\Delta d$ qui correspondent à une récompense valorisant la progression à chaque step, dans un objectif de reward shaping.

On définit d'abord les distances :

$d_r = || p_{pince} - p_{objet}||$

$d_p = || p^{xy}_{objet} - p^{xy}_{cible}||$

$d_z = z_{obj} - z_{init}$

La distance entre l'objet et la cible ignore la composante verticale pour s'affranchir des dimensions des objets. La composante verticale est gérée à part entière dans la distance $d_z$.

A partir des ces distances, on peut définir une fonction de récompense dense. Le choix s'est porté sur la fonction exponentielle qui présente les propriétés nécessaires à une récompense dense, à savoir bornée entre 0 et 1 (pour x négatif) et monotone. Elle est d'autre part lisse, avec une dérivée également monotone, qui permet d'encourager la récompense proche du but, tout en évitant une trop grande saturation pour des distances lointaines.

Les formules sont les suivantes :

$r_{reach} = e^{-2.5*d_r}$

$r_{place} = e^{-2.5*d_p}$

$r_{lift} = \frac{d_z}{0.3}$ (bornée sur [0,1])

$r_{grasp} = e^{-10*d_r} * e^{-1.5*\Delta v}$

La récompense pour l'action lift n'est pas conditionnée par une exponentielle car il n'y a pas de cible explicite. L'objectif ici est de rendre dense la prise de hauteur.

La récompense pour l'action grasp, la saisie de l'objet, est rendue dense en faisant l'hypothèse que si le robot tient l'objet dans sa pince, alors celui-ci se déplace à la même vitesse, l'écart étant mesuré par le terme $\Delta v$, et une distance identique.

Le terme de succès est le seul terme binaire, qui se déclenche à la réussite de la mission.

La fonction de récompense se décompose ainsi en plusieurs termes :

*   **Approche de l'objet par le robot :** $r_{reach} + \Delta d_r$, encourageant l'approche de l'objet à saisir avec un terme de shaping valorisant la progression de la bonne direction.
*   **Saisie de l'objet :** $r_{grasp}$, pour rendre dense une action initialement binaire.
*   **Mouvement de l'objet :** $r_{grasp} * r_{place}$, permettant de "forcer" un mouvement de l'objet vers la cible. Ce terme est assez permissif, car il est possible de tricher en faisant rouler l'objet sans le saisir explicitement. Il évite cependant au robot de rester immobile car la vitesse de l'objet est initialement nulle, ce qui tend à maximiser $r_{grasp}$.
*   **Levée de l'objet :**  $r_{grasp} * \Delta d_r$, un terme de shaping récompensant la progression de l'objet. Celui-ci est conditionné par la récompense de saisie pour éviter d'une part que le robot ne jette l'objet, d'autre part pour atténuer la pénalisation lors d'une chûte de l'objet.
*   **Approche de la cible par le robot :** $r_{lift} * \Delta d_p$, un terme de shaping récompensant la progression vers la cible du robot. Cette approche doit se faire avec l'objet saisi, ce qui est représenté avec le conditionnement par la récompense de levage.
*  **Succès :** Le succès est ici un indicateur binaire en cas de réussite de la tâche.

Chaque terme est pondéré par un coefficient croissant, permettant de donner plus d'importance aux tâches finales, jugées plus difficiles, et leur permettre d'émerger face à des tâches précédentes bien établies, qui apportent déjà une récompense importante.

---

> `Implémentation`

Pour réaliser l'entrainement, un algorithme SAC, importé depuis la librairie "Stable Baseline3", est utilisé avec les paramètres suivants :
*   learning_rate : 1e-4
*   buffer_size : 1 000 000
*   batch_size : 512
*   ent_coef : 'auto'
*   target_entropy : 'auto'
*   train_freq : 1 step
*   gradient_steps : 1 (n_env si plusieurs environnements parallèles)
*   learning_starts : 10 000
*   tau : 0.005
*   gamma : 0.95
*   training_steps : 2 000 000

Le choix de l'algorithme SAC a été fait compte tenu de la nature continue du problème à résoudre et de la récompense construite. L'algorithme SAC est efficace pour l'exploration grâce au contrôle de l'entropie qui permet de ne pas juste maximiser la récompense mais de garder une part de stochasticité dans le choix des actions. Grâce à ce mécanisme, l'algorithme SAC apparait plus efficace qu'un simple algorithme de "gradient policy" comme PPO et plus stable que d'autres algorithmes de la même famille comme DDPG.

Pour le choix des paramètres, la configuration se rapproche de ce qui est fait pour les applications de robotique, privilégiant un apprentissage lent pour limiter l'instabilité, des tailles de buffer et de batch importantes pour capturer la variété des actions et stabiliser l'apprentissage.

Le choix du paramètre gamma a été réalisé après quelques expérimentations sur l'évolution de la loss. Celui-ci a été baissé pour permettre de maitriser l'instabilité. En réduisant l'importance des récompenses les plus anciennes de l'épisode, on se focalise également sur les actions qui paraissent les plus significatives, ce qui peut entrainer une instabilité plus forte sur la récompense de l'épisode.

Le dernier entrainement a été poussé jusqu'à 2 millions d'étapes afin d'avoir une vision large de ce qu'il se passe, quitte à stagner dans la progression avant l'atteinte de cette limite.

### 2.2 Résultats

L'entrainement est insuffisant pour la réussite complète de la tâche. Sur les vidéos d'évaluation, on peut constater que le robot est capable de saisir la pomme et de la déplacer en partie vers la cible, le bol, dans le meilleur des cas. Il est cependant encore fragile sur les scénarios les plus adverses où il peut être bloqué par un obstacle ou perturbé par une disposition différente.

<video width="512" height="512" controls>
  <source src="videos/PnPBowl_RS.mp4" type="video/mp4">
</video>

Sur le jeu d'évaluation des 5 scénarios fournis, la récompense fluctue entre 382 et 2212 pour une valeur moyenne de 1670. Dans le meilleur cas, le robot arrive à saisir la pomme et l'amener vers le bol, sans la soulever assez pour éviter la collision.

![Evolution de la récompense](images/reward.png)

Dans un premier temps, on mesure l'évolution de la récompense. On constate une première phase légèrement décroissante, correspondant à la période de stabilisation de l'algorithme qui passe progressivement d'une epxloration aléatoire vers une exploitation des premiers signaux de progression. La phase suivante est une progression rapide vers un plateau qui est ensuite relativement constant jusqu'à la fin de l'entrainement. Au sein de ce plateau, la valeur de la récompense peut être très variable, avec parfois des échecs importants et quelques réussites.

![Détail des composants](images/reward_c.png)

En analysant le détail des différentes composantes, on remarque que l'évolution rapide correspond à l'apprentissage de la première tâche, l'approche de l'objet, ainsi que sa saisie (placer les pinces autour de l'objet). La suite est beaucoup plus lente, la capacité à lever l'objet apparait progressivement et tardivement, tandis que l'approche vers la cible n'évolue pas.

![Succès du lift](images/lift_success.png)

Pour mieux visualiser la réussite de la saisie et de la levée de l'objet, ce graphique présente la position verticale de l'objet, ainsi qu'un indicateur de succès. Celui-ci mesure la portion du scénario où l'objet est soulevé de 2cm par rapport à sa position initiale. On constate ainsi que l'objet tombe régulièrement, même en fin d'entrainement. Les premiers succès arrivement rapidement et se densifient progressivement sans que cela ne soit forcément systématique.

![Evolution des loss](images/loss.png)

La stabilité de l'entrainement est contrôlée par la mesure des loss, ici l'actor loss, en valeur absolue, et la critic loss. Les deux courbes suivent la même tendance, importance au départ le temps d'organiser l'espace (correspondant à la phase de décroissance de la récompense et le début de la progression). Après avoir atteint un seuil minimal, la loss remonte progressivement mais sans diverger. On peut en déduire que l'apprentissage présente une forme d'instabilité de par sa complexité mais que celle-ci reste contenue. La valeur de la critic loss peut sembler importante, autour de 5 pendant la majorité de l'entrainement. Les valeurs usuelles de stabilité sont plutôt en-dessous de 1.

![Evolution de l'entropie](images/entropy.png)

Enfin, on peut visualiser la stratégie d'exploration contrôlée par l'algorithme. On retrouve la même tendance que celle de la loss et de la récompense, avec un démarrage très exploratoire et une décroissance rapide jusqu'à atteindre un point de consolidation permettant l'exploitation de la politique courante. L'entropie remonte alors progressivement tout en restant contrôlée autour de 0.01, permettant de conserver un équilibre entre l'utilisation de la politique actuelle et son ajustement par le recours à une petite part d'epxloitation.

> `Problèmes rencontrés`

La récompense utilisée présente un défaut majeur dans l'articulation des différentes tâches. Si la première tâche est simple à mettre en place et l'unique solution pour démarrer, le robot rencontre un dilemme lorsqu'il doit bouger l'objet. En essayant de le saisir, il s'expose à faire une mauvaise action et être pénalisé, par exemple en le faisant tomber ou en l'éloignant de la cible. Il est ainsi tenté de valoriser les actions qui promeuvent une forme d'immobilisme, qui sont souvent les mieux récompensées, et de limiter sa recherche vers une politique encore plus rémunératrice mais complexe à stabiliser. L'entrainement en réussissant à équilibrer et stabiliser le compromis exploitation/exploration permet une émergence lente mais partielle de la saisie de l'objet, tandis que son déplacement vers la cible reste encore peu atteint. Le franchissement de cet optimum local pour passer d'une logique reach/grasp vers une logique lift/place apparait complexe.

Les premiers entrainements ont montré beaucoup d'instabilité. Le robot arrivait régulièrement à remplir la première tâche et à s'approcher à peu près correctement de la pomme. Cependant, à partir de cette étape, la problématique précédente tendait à faire diverger l'apprentissage qui n'arrivait pas à aller plus loin que cette étape. Le réglage des paramètres de l'algorithme, détaillés plus haut, a permis de conserver une certaine forme de stabilité pour permettre un entrainement long sans recontrer d'effondrement ou rester bloquer dans un optimum local.

### 2.3 Conclusion et perspectives

Le choix d'une récompense dense unique pour combiner toutes les sous-tâches dans un seul apprentissage parait trop optimiste. Si l'entrainement donne des résultats intéressants sur certains essais, il est encore trop limité pour atteindre le succès de la tâche et passer à une étape d'industrialisation.

La problématique de transition entre les différentes tâches suggère l'utilisation d'une approche de type curriculum learning, qui permettrait de bien distinguer chaque sous-tâche lors de l'apprentissage et d'éviter leur mise en concurrence pour améliorer la politique. Avec des seuils adaptés sur chaque terme de la récompense, il serait possible de détecter lorsqu'une sous-tâche semble maitrisée pour permettre au robot d'apprendre sur la suivante sans risquer de perdre ce qui a été acquis.

## 3) Pick and Place TQC 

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
Nos derniers essais avec cette méthode sont encourageant comme on peut le voir sur le graphe. l'entraînement montre une belle stabilité mais il faudrait probablement le maintenant pendant plusieurs millions de steps pour obtenir une politique exploitable.

![Evolution des loss](images/pnp_tqc.png)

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

Nous avons obtenu des premiers succès mais par manque de temps pour les entraînements, il a été difficile d'aller complètement au bout de la démarche. Pour améliorer notre solution, il faudrait essayer de lancer un entraînement sur un nombre extrêmement important de steps, tout en veillant à ce que celui-ci converge correctement.


## 4) Apprentissage par imitation pour une tâche de pick and place

L'apprentissage par renforcement est un outil qui permet au robot de découvrir des stratégies qu'un humain n'aurait pas forcément implémenté. Cependant, comme nous avons pu le constater dans les sections précédantes, mettre en place un apprentissage avec reward shaping reste un approche très manuelle et qui demande énormément de ressources en termes de puissance de calcul et de temps. De plus, cette méhode peut mener à des comportements absurdes.

Suite à ce constat nous avons exploré **l'apprentissage par imitation** pour résoudre la tâche de "Pick and Place" : au lieu de laisser le robot deviner, on lui montre quoi faire.

### **4.1 Behavioral Cloning**

 Les étapes de cette méthode sont les suivantes:

 - On collecte des données (via téléopération ou démonstration humaine)
 - et on entraîne un réseau de neurones (MLP) à prédire l'action suivante en fonction des observations.

 C'est cette approche que nous avons implémenté afin d'explorer ses apports lors de la réalisation d'une tâche atomique de type "Pick and Place".

### **4.2 RoBoCASA Dataset**

Ce dataset, issu du projet RoboCasa, représente un ensemble massif de données de démonstration destiné à l'entraînement de robots dans des environnements domestiques (cuisines).

Les données sont divisées entre un dataset de pré-entraînement (très large et diversifié) et un dataset cible (plus spécifique). Dans notre cas, nous avons privilégié les données cibles (donc de meilleure qualité) pour une tâche atomique de type `PickPlaceCounterToCabinet`.

Le dataset utilisé peut être téléchargé avec la comande suivante :

`python -m robocasa.scripts.download_datasets --tasks PickPlaceCounterToCabinet`

Pour plus d'information sur le dataset : [RoBo CASA Dataset](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html)


### **4.3 Architecture MLP**

Nous avons implémenté deux architectures ayant pour objectif de nous servir de baselines pour l'objectif recherché : 

- **SimpleBC**, qui utilise l'état proprioceptif du robot (16 dimensions) comme données d'entrée, et

- **SimpleBC2** qui prend en entrée l'état proprioceptif du robot (16 dimensions) plus l'état des objets (14 dimensions).

#### **SimpleBC**

C'est un MLP à trois couches cachées adoptant une structure en expansion puis compression:

- Le réseau projette d'abord l'état proprioceptif de dimension 16 dans un espace de caractéristiques de dimension 256, l'élargit à 512 pour apprendre des représentations intermédiaires plus riches, puis le comprime à nouveau à 256 avant de prédire l'action en dimension 12.

Puisque l'entrée se limite à l'état proprioceptif (sans la position de l'objet), le réseau doit apprendre implicitement la relation entre la pose du robot et l'action correcte uniquement à partir des données. La couche intermédiaire plus large (512) offre une capacité supplémentaire pour capturer ces dépendances non linéaires.

**Limites** :
Sans l'état de l'objet en entrée, le réseau est incapable de s'adapter à différentes positions de ce dernier. Il se contente concrètement de mémoriser les schémas de trajectoires présents dans les données d'entraînement.


#### **SimpleBC2**

C'est un MLP plus léger à deux couches cachées avec une largeur uniforme (256 dimensions seulement).

- L'entrée de dimension 30 concatène l'état proprioceptif (16 dimensions) et l'état des objets (14 dimensions), incluant des informations critiques comme la position relative entre la pince et l'objet (`obj_to_robot0_eef_pos`).

```
class SimpleBC(nn.Module):
    """Behavior Cloning MLP policy."""

    def __init__(self, input_dim=16, output_dim=12):
        super(SimpleBC, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, output_dim) 
        )
    
    def forward(self, x):
        return self.net(x)
```

Grâce à l'inclusion explicite de l'état de l'objet (notamment le vecteur relatif pince-objet), la mise en correspondance entre l'observation et l'action est beaucoup plus directe. Un réseau moins profond est suffisant, car l'entrée encode déjà les informations les plus pertinentes pour la tâche.

Cette architecture a reproduit volontairement la structure de l'acteur SAC de Stable Baselines3. Ce choix de conception permet un transfert direct des poids pré-entraînés par Behavioral Cloning vers un entraînement par Reinforcement Learning (SAC). Cette dernière approche n'est pas implémentée dans les présents travaux.

Actor architecture :

```
Actor(
  (features_extractor): FlattenExtractor(
    (flatten): Flatten(start_dim=1, end_dim=-1)
  )
  (latent_pi): Sequential(
    (0): Linear(in_features=96, out_features=256, bias=True)
    (1): ReLU()
    (2): Linear(in_features=256, out_features=256, bias=True)
    (3): ReLU()
  )
  (mu): Linear(in_features=256, out_features=12, bias=True)
  (log_std): Linear(in_features=256, out_features=12, bias=True)
)
```

SimpleBC2 code architecture :

```
class SimpleBC2(nn.Module):
    """Lighter Behavior Cloning MLP policy as in SAC"""

    def __init__(self, input_dim=30, output_dim=12):
        super(SimpleBC2, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, output_dim) 
        )
    
    def forward(self, x):
        return self.net(x)
```


### **4.4 Résultats**

#### **Entraînement du MLP**

Plusieurs entraînements ont été menés afin d'identifier le modèle qui permettait de réussir la tâche atomique de "Pick and Place". Quatre configurations d'entraînements ont été testées :

- **Scénario 1** :
    - MLP : `SimpleBC`
    - Données d'entrée : l'état proprioceptif du robot (16 dimensions)
    - Cross-validation : Non (entraînement sur la totalité du dataset)

- **Scénario 2** :
    - MLP : `SimpleBC`
    - Données d'entrée : l'état proprioceptif du robot (16 dimensions)
    - Cross-validation : Oui

- **Scénario 3** :
    - MLP : `SimpleBC2`
    - Données d'entrée : l'état proprioceptif du robot (16 dimensions) + l'état des objets (14 dimensions)
    - Cross-validation : Non (entraînement sur la totalité du dataset)

- **Scénario 4** :
    - MLP : `SimpleBC2`
    - Données d'entrée : l'état proprioceptif du robot (16 dimensions) + l'état des objets (14 dimensions)
    - Cross-validation : Oui

#### **Tests des scénarios**

- L'objet choisi pour nos tests c'est une pomme. Une fois qu'un modèle a été entraîné pour chaque scénario, ceux-ci ont été lancés et intégrés à tour de rôle dans la pipeline d'évaluation.

- Les scénarios 1 et 2 permettent au robot de se rapprocher de l'objet cible mais il arrive systématiquement à côté de l'objet cible.

- Le scénario 4 permet de se rapprocher de l'objet cible et de le toucher mais sans être capable de le saisir.

- Finalement c'est le scénario 3 qui a donnée le meilleur résultat: il se rapproche de l'objet et est capable de le placer dans le placard. 

---
**C'est donc le modèle qui correspond au scénario 3 et la video qui lui correspond qui sont inclus dans le livrable de ce projet :**

- `models/bc_model_robot_w_obs_no_cv.pth` contient le modèle.

- `videos/BehavioralCloning.mp4` pour la vidéo.
- 
<video width="512" height="512" controls>
  <source src="videos/BehavioralCloning.mp4" type="video/mp4">
</video>

---

#### **Discussion**

- La mise en application d'une approche par imitation de tye behavioral cloning a permis de mettre en place une tâche de "Pick and Place"

- Cette approche a montré une limite d'un point  de vue généralisation. Certes le modèle correspondant au Scénario 3 permet d'effectuer la tâche en question avec succès, il ne permet pas de réussir avec d'autres objets, *e.g.* une bouteille, une carrotte. 

- Il est important de noter que le modèle utilisé dans le scénario 4, même si moins pertinent que le scénario 3, c'est le seul qui met en application la cross-validation. L'image ci-dessous montre l'évolution de la fonction de perte lors de l'entraînement.

![Evolution de la loss](images/loss_plot_robot_w_obs_w_cv.jpeg)

- Malgré les inconvenients évoqués ci-dessus, le behavioral cloning nous a permis d'atteindre l'objectif recherché.

