# Le trou dans la preuve de Muninn, pas à pas, et pourquoi DDPM passe quand même

Sources : [THEORY_NOTES.md](THEORY_NOTES.md) §3, §4 et §7, expériences E14, E20 (audit oracle) et E22
(tableau 2 du poster). Chaque chiffre renvoie à un fichier `runs/…` (liste au §8).

## En bref

1. **L'erreur est une étape de la preuve, et elle concerne tous les samplers.** Pour borner le pas $k$, le
   papier remplace $f_\theta(x_k)-\tilde u_k$ (réseau appelé sur la chaîne complète) par
   $e_k=f_\theta(\tilde x_k)-\tilde u_k$ (réseau appelé sur la chaîne avec sauts). Il oublie donc la différence
   $f_\theta(x_k)-f_\theta(\tilde x_k)$, c'est-à-dire la réaction du réseau à l'écart déjà accumulé.
2. **L'inégalité qui en sort n'est ni toujours une surestimation, ni toujours une sous-estimation.** Elle
   majore le vrai écart quand la réaction du réseau rapproche les deux chaînes. Elle est fausse quand cette
   réaction les éloigne. L'audit compte les pas où elle est dépassée : de 2 à 69 % des pas selon le sampler et
   les données. À ces pas, ce n'est pas un majorant lâche, c'est une inégalité fausse.
3. **Avec DDPM, la borne finale tient quand même presque toujours, par compensation.** La constante
   $K_t=1/\sqrt{\alpha_t}$ est calculée avec le réseau figé. Pour la plupart des échantillons, elle est bien
   au-dessus du vrai facteur de croissance. La marge qui s'accumule ainsi absorbe les dépassements, d'environ
   1 % chacun. Avec FM + Euler, $K=1$ ne laisse aucune marge : les dépassements s'additionnent, et la borne
   finale casse pour 13 à 80 % des échantillons.
4. **Une conclusion qui tient par compensation ne vaut pas preuve.** Même avec DDPM, la borne finale casse
   pour 1 à 4 % des échantillons sur 8 Gaussiennes, dans le réglage du papier. Et la marge qui sauve la
   validité supprime aussi le gain de vitesse : sur le planner U-maze, Muninn sous son propre certificat
   garde 98 à 100 appels sur 100 (tableau 2).

## 1. Notations

Un pas d'échantillonneur, où $u_k=f_\theta(x_k,t_k)$ est la sortie du réseau (une vitesse pour FM, un bruit
$\varepsilon$ pour DDPM et DDIM) :

$$
x_{k+1}=a_k\,x_k+b_k\,u_k\;\big(+\,\sigma_k\xi_k\ \text{pour DDPM}\big).
$$

| sampler | $a_k$ | $b_k$ | constantes du papier |
|---|---|---|---|
| Euler (FM) | $1$ | $h=1/N$ | $K=1$, $L'=h$ |
| DDPM | $1/\sqrt{\alpha_t}$ | $-\beta_t/\big(\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}\big)$ | $K_t=1/\sqrt{\alpha_t}>1$ |
| DDIM | $\sqrt{\bar\alpha_{t-1}/\bar\alpha_t}$ | $\sqrt{1-\bar\alpha_{t-1}}-\sqrt{\bar\alpha_{t-1}}\sqrt{1-\bar\alpha_t}/\sqrt{\bar\alpha_t}\ (<0)$ | $K_t>1$ |

Dans le papier, $K=\lvert a\rvert$ et $L'=\lvert b\rvert$ (« read off the update coefficients »), comme dans
[muninnx/diffusion/ddpm.py](muninnx/diffusion/ddpm.py). En diffusion, le temps va de $T$ à $1$ : le pas $k$
correspond à $t=T-k$.

On fait tourner deux chaînes, avec le même bruit initial et le même bruit d'échantillonneur $\xi_k$ (il
s'annule donc dans la différence) :

- la **chaîne complète** $x_k$ appelle le réseau à chaque pas ;
- la **chaîne avec sauts** $\tilde x_k$ réutilise, à un pas de reuse, la dernière sortie calculée
  ($\tilde u_k$ = cache). À un pas de recalcul, elle prend $\tilde u_k=f_\theta(\tilde x_k)$.

On note :

- l'**écart** $\Delta_k=x_k-\tilde x_k$, avec $\Delta_0=0$ ;
- l'**erreur de reuse** (définition du papier, p. 3) $e_k=f_\theta(\tilde x_k)-\tilde u_k$, avec le réseau
  appelé **sur l'état dérivé** $\tilde x_k$. Elle est nulle aux pas de recalcul ;
- le **certificat** (Eq. 5 du papier) :
  $d=\Gamma\lVert\Delta_N\rVert\le\Gamma\sum_{k\in\mathcal R}L_k\lVert e_k\rVert\le\eta$, avec
  $L_k=L'_k\prod_{j>k}K_j$, $\Gamma=1/\sqrt H$ et $\mathcal R$ l'ensemble des pas de reuse.

## 2. L'étape fausse : l'erreur par pas

### 2.1 Ce que fait le papier

Comme le bruit s'annule, $\Delta_{k+1}=a_k\Delta_k+b_k\big(f_\theta(x_k)-\tilde u_k\big)$. Le papier écrit
(Eq. 1, p. 3, reprise en hypothèse dans l'annexe, Eq. 94) :

$$
\lVert\Delta_{k+1}\rVert
\;\overset{\text{vrai}}{\le}\;
K_k\lVert\Delta_k\rVert+L'_k\big\lVert f_\theta(x_k)-\tilde u_k\big\rVert
\;\overset{\text{faux}}{=}\;
K_k\lVert\Delta_k\rVert+L'_k\lVert e_k\rVert .
$$

La première inégalité est l'inégalité triangulaire, elle est juste. L'égalité qui suit est fausse :

$$
f_\theta(x_k)-\tilde u_k
=\underbrace{f_\theta(x_k)-f_\theta(\tilde x_k)}_{=\ \bar J_k\Delta_k\ \text{: oublié}}
+\underbrace{f_\theta(\tilde x_k)-\tilde u_k}_{=\ e_k},
\qquad
\bar J_k=\int_0^1\frac{\partial f_\theta}{\partial x}\big(\tilde x_k+s\Delta_k\big)\,ds .
$$

Attention au sens : $e_k$ est défini avec le réseau **sur la chaîne dérivée**. Le terme qui apparaît dans
l'inégalité vraie, lui, a le réseau **sur la chaîne complète**. Les deux diffèrent de $\bar J_k\Delta_k$.
Cette différence est nulle tant que $\Delta_k=0$, donc jusqu'au premier reuse. Ensuite, elle est non nulle à
**chaque** pas, y compris aux pas de recalcul.

Un pas de recalcul montre le problème le plus clairement. Là, $e_k=0$, et le papier affirme
$\lVert\Delta_{k+1}\rVert\le K_k\lVert\Delta_k\rVert$, comme si le réseau ignorait son entrée. En réalité,
$\Delta_{k+1}=(a_kI+b_k\bar J_k)\Delta_k$.

**La version exacte** (Proposition 1 du poster) :

$$
\Delta_{k+1}=(a_kI+b_k\bar J_k)\,\Delta_k+b_k\,e_k
\quad\Longrightarrow\quad
\Delta_N=\sum_{k\in\mathcal R}b_k\,M_{k+1\to N}\,e_k,
\qquad
M_{k+1\to N}=\prod_{j>k}\big(a_jI+b_j\bar J_j\big).
$$

Les poids du papier correspondent à cette formule avec $\bar J_j=0$, c'est-à-dire avec un réseau qui ignore
son entrée.

### 2.2 Surestimation ou sous-estimation ? Ça dépend du pas

L'inégalité affirmée compare deux quantités :

$$
\underbrace{\big\lVert(a_kI+b_k\bar J_k)\Delta_k+b_ke_k\big\rVert}_{\text{vrai écart}}
\quad\text{et}\quad
\underbrace{\lvert a_k\rvert\,\lVert\Delta_k\rVert+\lvert b_k\rvert\,\lVert e_k\rVert}_{\text{ce que le papier affirme}} .
$$

On appelle $\rho_k=\lVert(a_kI+b_k\bar J_k)\Delta_k\rVert/\lVert\Delta_k\rVert$ le vrai facteur de
croissance du pas, mesuré le long de l'écart. Deux cas :

- **Si $\rho_k\le K_k$**, la réaction du réseau resserre les chaînes. L'inégalité affirmée est alors vraie
  (par l'inégalité triangulaire) : c'est un majorant, éventuellement lâche. C'est une **surestimation**.
- **Si $\rho_k>K_k$**, à un pas de recalcul ($e_k=0$), l'inégalité est fausse :
  $\lVert\Delta_{k+1}\rVert=\rho_k\lVert\Delta_k\rVert>K_k\lVert\Delta_k\rVert$. C'est une
  **sous-estimation** : la « borne » passe sous la vraie valeur. À un pas de reuse, elle peut tenir ou non,
  selon la direction de $e_k$.

Une borne qui est dépassée n'est donc pas un majorant. C'est exactement ce que l'audit mesure : la part des
pas où elle est dépassée (§4). Les pas de recalcul isolent le cas le plus pur : avec $e_k=0$, ils testent
seulement $\rho_k\le K_k$, c'est-à-dire l'hypothèse du réseau figé.

### 2.3 Quand $\rho_k$ dépasse-t-il $K_k$ ? La formule de Tweedie

On idéalise ici le réseau en débruiteur optimal. Tweedie relie alors le Jacobien du réseau à la covariance
a posteriori $\Sigma=\mathrm{Cov}[x_{\text{data}}\mid x_t]$. On note $\mathrm{SNR}=\bar\alpha/(1-\bar\alpha)$.

**Paramétrisation $\varepsilon$ (DDPM, DDIM).** On a
$\varepsilon(\tau)=\big(\tau-\sqrt{\bar\alpha}\,m(\tau)\big)/\sqrt{1-\bar\alpha}$, avec
$\partial m/\partial\tau=\frac{\sqrt{\bar\alpha}}{1-\bar\alpha}\Sigma$. Donc

$$
\frac{\partial\varepsilon}{\partial\tau}=\frac{1}{\sqrt{1-\bar\alpha}}\big(I-\mathrm{SNR}\cdot\Sigma\big).
$$

Pour un pas DDPM, le long d'une direction propre de $\Sigma$ de variance $\sigma^2$ :

$$
\rho=\frac{1}{\sqrt{\alpha_t}}\Big[1-\frac{\beta_t}{1-\bar\alpha_t}\big(1-\mathrm{SNR}_t\,\sigma^2\big)\Big].
$$

DDIM a la même structure ($b<0$), donc le même seuil. Trois cas :

| où est l'échantillon | $\sigma^2$ | $\rho$ face à $K$ | inégalité du pas |
|---|---|---|---|
| décidé : dans un mode étroit, ou bruit fort (on a toujours $\sigma^2\le$ variance des données) | $<1/\mathrm{SNR}$ | $\rho<K$ | vraie, avec marge |
| données localement plates | $=1/\mathrm{SNR}$ | $\rho=K$ exactement (car $\partial\varepsilon/\partial\tau=0$) | vraie, sans marge |
| indécis entre deux modes (frontière de bassin) | $>1/\mathrm{SNR}$ | $\rho>K$ | **fausse** |

**Paramétrisation vitesse (FM + Euler).** On a $v=(m-x)/(1-t)$, donc
$\partial v/\partial x=\frac{1}{1-t}\big[\frac{t}{(1-t)^2}\Sigma-I\big]$ et $\rho=1+h\lambda$
(THEORY_NOTES §4). On a $\rho>K=1$ dès que $\sigma^2>(1-t)^2/t=t/\mathrm{SNR}$, un seuil **plus bas** que
celui de DDPM. Sur des données plates, $\sigma^2=1/\mathrm{SNR}>t/\mathrm{SNR}$, d'où $\rho=1+h/t>1$ :
l'inégalité est déjà fausse.

**C'est la différence essentielle.** En paramétrisation $\varepsilon$, l'hypothèse « réseau figé » est
exacte sur des données plates et pessimiste dans les modes : la constante $K$ du papier tombe, par chance, du
côté sûr pour la plupart des échantillons. En paramétrisation vitesse, la même hypothèse est optimiste dès
que les données sont plates. FM sur checkerboard, dont les cases sont plates, est donc le pire cas.

## 3. Du pas au certificat final : la marge

### 3.1 La borne courante

Le papier déroule la récurrence (annexe, Eq. 95) : $B_0=0$ et $B_{k+1}=K_kB_k+L'_k\lVert e_k\rVert$, donc
$B_N=\sum_{k\in\mathcal R}L_k\lVert e_k\rVert$. C'est la forme close de l'Eq. 5. Notre code vérifie que les
deux coïncident, à $10^{-6}$ près.

Si l'inégalité du pas tenait partout, une récurrence donnerait $\lVert\Delta_k\rVert\le B_k$ pour tout $k$,
puis $d\le\Gamma B_N$. Comme le pas échoue, la récurrence ne prouve rien. La conclusion
$\lVert\Delta_k\rVert\le B_k$ peut néanmoins rester vraie si $B_k$ garde de la marge.

### 3.2 Comment la marge évolue

Posons $r_k=\lVert\Delta_k\rVert/B_k$ : la borne courante tient tant que $r_k\le1$. À un pas de recalcul
($e_k=0$), on a exactement :

$$
r_{k+1}=r_k\cdot\frac{\rho_k}{K_k}.
$$

À un pas de reuse, la nouvelle erreur s'ajoute avec le même poids $\lvert b_k\rvert\lVert e_k\rVert$ des deux
côtés. Ce qui compte, c'est donc le rapport $\rho_k/K_k$, pas le fait que $K_k>1$. Si l'on avait
$\rho_k=1{,}01\,K_k$ partout, avoir $K=1/\sqrt\alpha>1$ ne sauverait rien.

- **DDPM, échantillon décidé** ($\Sigma\approx0$) :
  $\rho/K=1-\beta_t/(1-\bar\alpha_t)=\mathrm{SNR}_t/\mathrm{SNR}_{t-1}<1$. Ce produit se télescope : du pas
  $t$ au pas $s$, la marge vaut $\mathrm{SNR}_t/\mathrm{SNR}_s$. Elle est minuscule pour une erreur commise
  tôt, quand $\mathrm{SNR}_t\approx0$.
- **DDIM** : le même calcul donne $\sqrt{\mathrm{SNR}_t/\mathrm{SNR}_s}$, donc moins de marge. C'est
  cohérent avec E14 : au pas 5, le rapport médian vraie propagation / poids du papier vaut 0,04 en DDPM et
  0,19 en DDIM, avec $\sqrt{0{,}04}=0{,}20$.
- **Pas en échec** : $\rho/K\approx1{,}01$. Sur les échantillons, la médiane du pire pas vaut entre 1,006
  et 1,020 (tableau du §5).
- **FM + Euler** : $K=1$, et $\rho\approx1+h/t$ sur des données plates. Il n'y a aucune marge, et des excès
  d'environ 1 % sur deux tiers des pas finissent par s'accumuler. Pour l'ordre de grandeur,
  $1{,}01^{60}\approx1{,}8$, à comparer à la propagation / $L_k$ médiane de 1,6 sur checkerboard.

Donc oui : avec DDPM, la borne grossit plus vite que l'écart réel à la plupart des pas, et c'est ce qui
redonne une borne finale le plus souvent valide. La raison n'est pas que $1/\sqrt\alpha>1$, mais que
$1/\sqrt\alpha$ est au-dessus du vrai facteur, qui est souvent inférieur à 1.

### 3.3 Pourquoi ce n'est quand même pas une preuve

- **C'est une compensation entre deux approximations.** La première, l'oubli de la réaction du réseau,
  peut jouer dans les deux sens. La seconde, la constante calculée réseau figé, est pessimiste en
  paramétrisation $\varepsilon$ pour les échantillons décidés. Rien dans les hypothèses du papier ne garantit
  que la seconde couvre la première.
- **La compensation casse là où un échantillon reste longtemps sur une frontière de bassin.** DDPM sur
  8 Gaussiennes, avec la zone interdite du papier (10 pas) : la borne courante casse pour 1,1 à 4,3 % des
  échantillons, et la borne finale aussi (elle tient pour 95,7 à 98,9 % des 5 000 échantillons pas à pas,
  96,3 à 98,8 % dans E20).
- **La marge dépend de l'endroit où tombent les reuses.** Même modèle, avec une zone interdite de 5 pas :
  la borne finale tient pour 100 % des échantillons, avec un $d/B$ médian de 0,042 contre 0,070. C'est
  vraisemblablement parce que les reuses aux pas 5 à 9, où $L_k$ est énorme, gonflent la borne.
- **À l'inverse, une borne finale qui tient ne prouve pas que l'argument a tenu.** Avec FM sur
  8 Gaussiennes, la borne courante casse en cours de route puis redevient vraie à la fin pour 60 à 62 % des
  échantillons. Avec DDIM sur 8 Gaussiennes, c'est le cas de 5 % d'entre eux.

## 4. Comment on le montre : l'audit oracle (E20)

**Pourquoi un oracle.** Muninn tel qu'il est déployé estime $e_k$ avec un probe et une borne conforme. Un
échec pourrait alors venir de la statistique. L'oracle supprime cette source : il applique le même
Algorithme 1, mais avec le **vrai** $e_k$, obtenu par un appel réseau supplémentaire sur l'état caché. Les
inégalités du papier deviennent alors déterministes : elles doivent tenir pour **chaque** échantillon et
**chaque** pas. Un seul échec contredit l'argument, pas la calibration.

**Protocole** ([scripts/e20_certificate_audit.py](scripts/e20_certificate_audit.py),
[scripts/e20_stepwise.py](scripts/e20_stepwise.py)) :

1. On fait tourner la chaîne complète et la chaîne avec sauts, avec le même bruit initial et le même bruit
   d'échantillonneur.
2. **Règle de reuse** : on réutilise si $\Gamma L_k\lVert e_k\rVert\le$ budget restant, avec un retard
   maximal de 10. Le reuse est interdit dans les 10 premiers et les 10 derniers pas (réglage du papier, annexe
   Eq. 87, dossiers `e20_forbid10/`), ou dans les 5 premiers et derniers (notre défaut, dossiers `e20/`).
3. **Budget** : $\eta$ est trouvé par bissection pour que 25 % ou 50 % des pas soient réutilisés en
   moyenne. Les samplers sont ainsi comparés à niveau de cache égal, car $\eta$ n'a pas la même échelle d'un
   sampler à l'autre (de 0,08 à 0,23 en FM, de 5 à 9 en DDPM, de 0,3 à 0,7 en DDIM).
4. **Trois vérifications par échantillon**, en float64 avec une tolérance relative de $10^{-9}$, pour que
   les quasi-égalités ($e_k=0$ aux pas de recalcul) ne soient pas tranchées par l'arrondi :
   - **locale** (Eq. 1 / 94) : $\lVert\Delta_{k+1}\rVert\le K_k\lVert\Delta_k\rVert+L'_k\lVert e_k\rVert$ à
     chaque pas ;
   - **courante** (Eq. 95) : $\lVert\Delta_{k+1}\rVert\le B_{k+1}$ ;
   - **finale** (Eq. 5) : $d\le\Gamma B_N$.
5. **Référence exacte** (Proposition 1, non linéarisée) :
   $B_{\text{exact}}=\Gamma\sum_k\lVert F_{k+1\to N}(\tilde x_{k+1}+b_ke_k)-F_{k+1\to N}(\tilde x_{k+1})\rVert$,
   où $F_{k+1\to N}$ fait tourner le sampler complet à partir du pas $k+1$. Les termes se télescopent
   exactement en $\Delta_N$ (résidu $\le3\cdot10^{-3}$), et $d\le B_{\text{exact}}$ tient pour 100 % des
   échantillons dans tous les cas. Notre pipeline est donc cohérent : les échecs viennent de la borne du
   papier, pas de notre code.
6. **Propagation / $L_k$** $=B_{\text{exact}}/B_{\text{paper}}$ : l'effet réel des erreurs de reuse sur le
   plan final, divisé par ce que les poids du papier en comptent. En dessous de 1, le papier a de la marge ;
   au-dessus, il sous-compte.

## 5. Tableau 1 du poster : l'oracle

Tous les chiffres toys sont obtenus en réglage papier (zone interdite de 10 pas), avec 25 % et 50 % de pas
réutilisés (fourchette sur les deux niveaux). Les lignes U-maze ne sont disponibles qu'avec une zone interdite
de 5 pas, sans audit pas à pas.

| sampler | données | pas où (1) échoue | (1) finale tient | propagation / $L_k$ : médiane · p99 |
|---|---|---|---|---|
| FM + Euler | checkerboard | **67–69 %** | **20–21 %** | **1,6** · **11–16** |
| FM + Euler | 8 Gaussiennes | **40–41 %** | **85–87 %** | 0,8–0,9 · **1,8–2,1** |
| FM + Euler | U-maze (zone 5) | non mesuré | **29–42 %** | **1,7–1,8** · **34–59** |
| VP + DDIM | checkerboard | **12 %** | **93–95 %** | 0,35–0,44 · **3,7–3,9** |
| VP + DDIM | 8 Gaussiennes | **2 %** | **99,96 %** | 0,18–0,23 · 0,72–0,75 |
| VP + DDPM | checkerboard | **18–20 %** | 100 % | 0,20–0,29 · **1,3–1,4** |
| VP + DDPM | 8 Gaussiennes | **25 %** | **96–99 %** | 0,15–0,30 · **2,0–2,1** |
| VP + DDPM | U-maze (zone 5) | non mesuré | 100 % | 0,04–0,05 · 0,12–0,14 |

En gras : les valeurs où l'affirmation du papier échoue.

**Les colonnes**

- **Pas où (1) échoue** : part des pas « actifs » (après le premier reuse, où $\Delta_k\ne0$, soit 89 pas
  sur 100 ici) où l'inégalité locale est dépassée. Source : `e20_forbid10/stepwise.json`, champ
  `local.share_of_active_steps`.
- **(1) finale tient** : part des échantillons avec $d\le\Gamma B_N$. Source : `e20_forbid10/results.json`,
  champ `oracle.holds_paper.frac`.
- **Propagation / $L_k$** : $B_{\text{exact}}/B_{\text{paper}}$ par échantillon. Source : même fichier, champ
  `oracle.propagation_over_paper`.

**Ce qu'il faut lire**

- **La colonne « pas » n'est nulle nulle part : l'étape est fausse pour tous les samplers.** C'est le point
  logique. Il ne dépend pas de la borne finale.
- **La colonne « finale » dépend de la marge, pas du taux d'échec par pas.** DDPM échoue à plus de pas que
  DDIM (18 à 25 % contre 2 à 12 %), et pourtant sa borne finale tient mieux. La raison : pour un échantillon
  décidé, le rapport vraie croissance / croissance comptée vaut $\mathrm{SNR}_t/\mathrm{SNR}_s$ en DDPM, soit
  le carré de celui de DDIM, donc un rapport beaucoup plus petit et une marge beaucoup plus grande (§3.2).
- **La colonne « propagation » montre où se trouve la marge.** Avec VP, la médiane est inférieure à 1 (le
  papier sur-compte la plupart des échantillons), mais le p99 dépasse souvent 1 (il sous-compte la queue).
  Avec FM, la médiane dépasse déjà 1 sur checkerboard.
- **Un p99 supérieur à 1 n'implique pas que la borne finale casse.** Sur DDPM checkerboard, le p99 vaut
  1,3–1,4 et la borne finale tient pour 100 % des échantillons. La raison : $B_{\text{exact}}$ additionne les
  normes des contributions de chaque reuse, alors que $d$ est la norme de leur somme. Les contributions se
  compensent en partie.

**Détail de l'audit pas à pas** (même réglage, `e20_forbid10/stepwise.json`, 5 000 échantillons par niveau)

| sampler | données | pas actifs en échec | dont pas de recalcul | dont pas de reuse | échantillons avec ≥ 1 pas en échec | ≥ 1 pas avec excès > 1 % | excès du pire pas (médiane) | borne courante cassée | finale tient |
|---|---|---|---|---|---|---|---|---|---|
| FM + Euler | checkerboard | 67–69 % | 68–70 % | 66 % | 99 % | 93–94 % | +1,4–1,5 % | 85–87 % | 20–21 % |
| FM + Euler | 8 Gaussiennes | 40–41 % | 33–53 % | 31–56 % | 100 % | 32–38 % | +1,0 % | 75 % | 85–87 % |
| VP + DDIM | checkerboard | 12 % | 15–16 % | 5–9 % | 79–80 % | 17 % | +0,1 % | 8–9 % | 93–95 % |
| VP + DDIM | 8 Gaussiennes | 2 % | 0,4–1,2 % | 3–5 % | 9–12 % | 5–6 % | aucun | 5 % | 100 % |
| VP + DDPM | checkerboard | 18–20 % | 25–30 % | 6–8 % | 88–89 % | 39–51 % | +0,6–1,1 % | 0 % | 100 % |
| VP + DDPM | 8 Gaussiennes | 25 % | 31–37 % | 9–14 % | 66–68 % | 53–62 % | +1,2–2,0 % | 1,1–4,3 % | 96–99 % |

Trois choses ressortent de ce tableau :

- **Avec DDPM, ce sont surtout les pas de recalcul qui échouent** (25 à 37 %). C'est le test pur de
  l'hypothèse du réseau figé (§2.2). Aux pas de reuse, l'erreur nouvelle ajoutée au membre de droite absorbe
  une partie des cas.
- **Les excès sont petits** (environ 1 % au pire pas pour l'échantillon médian, plus de 10 % pour moins de
  1 % des échantillons). **La borne courante, elle, se comporte très différemment selon la marge** :
  0 à 4 % d'échantillons cassés avec DDPM, contre 85 à 87 % avec FM sur checkerboard.
- **« Excès du pire pas : aucun »** (DDIM, 8 Gaussiennes) signifie que l'échantillon médian n'a aucun pas en
  échec.

## 6. Tableau 2 du poster : ce que ça coûte en vrai (E22, planner U-maze)

Ce tableau donne le nombre d'appels réseau (NFE) par plan, une fois la garantie
$\mathbb P[d>\eta]\le\alpha$ certifiée de bout en bout par Learn-then-Test (§3.1 du poster), avec
$\alpha=\delta=0{,}05$. Chaque valeur est la moyenne de 3 seeds ; « -- » signifie que rien n'est
certifiable.

| $\eta$ | Euler | Muninn | AB2 | sans $G$ | **nous** | +probe | Muninn† | static | Muninn | sans $G$ | **nous** | +probe | Muninn† |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | *FM + Euler-100, $d$ à l'ODE exacte* | | | | | | | *VP + DDPM-100, $d$ à la chaîne complète* | | | | | |
| 0,005 | -- | -- | 84,7 | 97,3 | **66,1** | 72,5 | 100 (0,0 %) | 100 | 100 | 100 | 100 | 100 | 100 (0,0 %) |
| 0,01 | -- | -- | 51,7 | 47,3 | **40,5** | 41,6 | 99,0 (1,4 %) | 100 | **99,0** | 100 | 100 | 100 | 100 (0,0 %) |
| 0,02 | 273 | -- | 33,0 | 34,8 | **30,3** | 32,0 | 98,0 (2,2 %) | 100 | 99,0 | 94,1 | 92,9 | **89,5** | 100 (0,0 %) |
| 0,05 | 113 | -- | **20,7** | 26,5 | 21,7 | 21,8 | 95,1 (4,9 %) | 100 | 99,0 | 75,6 | **74,6** | 75,6 | 100 (0,0 %) |
| 0,1 | 57,3 | 97,1 | 15,3 | 17,8 | **14,7** | 16,7 | 90,2 (**9,7 %**) | 100 | 99,0 | 64,0 | **62,9** | 64,3 | 100 (0,0 %) |
| 0,2 | 28,0 | 94,1 | **11,0** | 12,9 | 11,2 | 13,4 | 79,5 (**8,5 %**) | 100 | 98,0 | 47,0 | **46,1** | 48,5 | 99,0 (0,1 %) |
| 0,5 | 9,3 | 19,9 | **6,7** | 10,0 | 10,2 | 12,3 | 47,9 (3,0 %) | 70,0 | 97,1 | 29,1 | **28,1** | 29,0 | 99,0 (0,1 %) |
| 1 | 5,0 | 19,9 | **4,3** | 10,0 | 10,2 | 12,3 | 19,9 (1,5 %) | 45,0 | 97,1 | 22,0 | **21,4** | 23,2 | 99,0 (0,1 %) |
| 2 | **2,0** | 19,9 | **2,0** | 10,0 | 10,2 | 12,3 | 19,9 (0,1 %) | 20,7 | 96,1 | **19,2** | 19,4 | 21,3 | 98,0 (0,0 %) |

**Les colonnes**

- **Euler, AB2** : pas uniformes, Euler ou Adams–Bashforth 2 (le nombre de pas est le réglage certifié).
- **Muninn** : la règle de Muninn (probe et borne conforme), dont le budget est le réglage certifié par
  Learn-then-Test.
- **sans $G$** : notre règle apprise, qui ne prédit que l'erreur au pas.
- **nous** : la règle qui prédit l'effet de l'erreur sur le plan final (AB2 avec extrapolation en FM, reuse
  de Muninn en VP).
- **+probe** : la même règle, qui voit aussi le probe de Muninn.
- **static** : un appel tous les $m$ pas.
- **Muninn†** : Muninn sous **son propre** certificat (budget $=\eta$, $d$ mesuré par rapport à la chaîne
  complète qu'il accélère). La cellule donne les NFE et, entre parenthèses, la pire violation sur les 3 seeds
  (en gras si elle dépasse 5 %). C'est le Muninn déployé tel que le papier le décrit.

Sources : `runs/maze2d_umaze/maze_unet_cond/e22/seed*/` (FM) et `runs/maze2d_umaze/maze_unet_vp/e22/seed*/`
(VP), agrégés par [scripts/e22_table.py](scripts/e22_table.py).

**Ce qu'il faut lire, pour l'histoire de la borne**

1. **Avec FM, Muninn† viole sa promesse** : 9,7 % et 8,5 % à $\eta=0{,}1$ et $0{,}2$, au-dessus de
   $\alpha=5$ %. Le trou ne se voit donc pas seulement dans l'oracle : il se voit aussi dans la méthode
   déployée, sur un vrai planner.
2. **Avec DDPM, Muninn† est valide** (au plus 0,1 % de violation), **mais il garde 98 à 100 appels sur
   100**. Sur ce planner, la borne est 63 à 67 fois trop lâche ($d/B$ médian de 0,015 à 0,016, E20 avec une
   zone de 5 pas). La marge qui sauve la validité consomme tout le budget : la garantie tient parce que
   Muninn ne saute presque rien.
3. **Avec un certificat de bout en bout, le même mécanisme de reuse descend bien plus bas.** Sur DDPM, notre
   règle passe à 21–75 appels dès $\eta\ge0{,}05$, et même la cadence fixe descend à 20,7 appels à
   $\eta=2$. La règle de Muninn, elle, reste à 96–99 appels, même quand son budget est certifié de bout en
   bout (colonne Muninn) : ses poids $L_k$, énormes en début de chaîne, placent mal les reuses (c'est une
   interprétation).

## 7. À corriger dans le poster

1. **Colonne « steps (1) fails » du tableau 1.** Elle vient des runs avec une zone interdite de 5 pas,
   alors que la légende et les deux autres colonnes sont en réglage 10. Les valeurs en réglage 10, calculées
   maintenant : 67–69 %, 40–41 %, 12 %, 2 %, 18–20 %, 25 % (au lieu de 64–66, 38–39, 11, 2, 17–21, 21–25).
   Les conclusions ne changent pas.
2. **Paragraphe « Why DDPM passes ».** Les chiffres « 7–25× » et « 13–67× » viennent des runs avec une
   zone de 5 pas, U-maze compris. Dans le réglage du tableau (zone de 10 pas, toys), le papier sur-compte la
   croissance de 3 à 7 fois (1/0,30 à 1/0,15) et la borne est 9 à 14 fois trop lâche ($d/B$ médian de 0,070 à
   0,108). Sur U-maze (zone de 5 pas), c'est 20 à 23 fois et 63 à 67 fois. Il faut choisir un réglage et
   s'y tenir. « About 1 % each » est correct (+0,6 à +2,0 %).
3. **Lignes U-maze du tableau 1 (TODO).** On peut remplir « final » et « propagation » à partir de
   `runs/maze2d_umaze/*/e20/results.json`, mais ces runs ont une zone de 5 pas. Pour la colonne « pas » et la
   cohérence, il faut relancer E20 avec `--forbid 10`, puis `e20_stepwise.py` sur ces deux modèles.
4. **Formulation.** Pour éviter le malentendu « c'est juste une surestimation », on peut ajouter :
   *the step is not loose but false; DDPM passes because a second approximation errs the other way.*

## 8. Reproduire

```bash
# Oracle, réglage du papier (zone interdite 10) : tableau 1, colonnes final et propagation
PYTHONPATH=.:scripts python scripts/e20_certificate_audit.py --ckpt runs/ddpm_8gaussians/model.pt \
    --forbid 10 --out runs/ddpm_8gaussians/e20_forbid10/results.json
# Audit pas à pas sur les mêmes budgets : colonne « pas », tableau détaillé du §5
PYTHONPATH=.:scripts python scripts/e20_stepwise.py --ckpt runs/ddpm_8gaussians/model.pt \
    --e20 runs/ddpm_8gaussians/e20_forbid10/results.json \
    --out runs/ddpm_8gaussians/e20_forbid10/stepwise.json --double
# Même chose pour runs/ddpm_checkerboard, runs/toy_checkerboard, runs/toy_8gaussians_b16k
# Tableau 2
python scripts/e22_table.py
```

Fichiers utilisés :

- `runs/{toy_checkerboard,toy_8gaussians_b16k,ddpm_checkerboard,ddpm_8gaussians}/e20_forbid10/{results,stepwise}.json`
- les mêmes avec `e20/` pour le réglage avec une zone de 5 pas
- `runs/maze2d_umaze/{maze_unet_cond,maze_unet_vp}/e20/results.json`
- `runs/maze2d_umaze/*/e22/seed*/`
