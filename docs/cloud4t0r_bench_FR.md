# `cloud4t0r_bench` : benchmark local des modèles (`tools/model_bench.py`)

Version française de [cloud4t0r_bench.md](cloud4t0r_bench.md).

Un benchmark fixe pour **comparer des modèles locaux et des réglages sur la même machine**, avec un historique JSONL
optionnel. Il envoie les mêmes requêtes à chaque fois à n'importe quel serveur compatible OpenAI (un serveur Maya ou un
autre), calcule plusieurs indices et enregistre un enregistrement par run pour pouvoir comparer les résultats plus
tard.

Il complète `./maya.sh --bench` (vitesse d'une requête) et `tools/agent_bench.py` (charge concurrente type agent) :
celui-ci ajoute une suite compacte de capacités (dont tool calling, multi-tours, sécurité, vision et code C), ainsi
que les jeux de données publics complets MMLU et GSM8K (ou des sous-échantillons représentatifs), le tout avec la
même notation et le même historique.

Tout est en Python standard (aucune dépendance externe). L'outil est dans `tools/model_bench.py`, la suite fixe dans
`bench/model_suite_v1.json`, et les tests unitaires dans `tools/test_model_bench.py`.

---

## 1. Démarrage rapide

> **Prérequis — démarrer le modèle d'abord.** `tools/model_bench.py` n'est qu'un client : il ne démarre pas, n'arrête
> pas, ne charge pas et ne configure pas le modèle. Le serveur du modèle doit **déjà être lancé et prêt sur la machine
> locale** (ou sur une machine joignable si tu passes son URL avec `--url`) avant toute commande `run`. Par défaut il
> interroge `http://127.0.0.1:8080`, donc le modèle doit être démarré localement sur le port 8080 (par exemple avec
> `./maya.sh` et ta config). Attends la ligne `ready:` du serveur (le premier démarrage d'un modèle peut être long,
> surtout avec la calibration initiale) ou vérifie avec `curl -s http://127.0.0.1:8080/v1/models` ; si rien n'écoute,
> le bench échoue sur une erreur de connexion. Quand tu changes de modèle ou de réglages, arrête l'ancien serveur et
> démarre le nouveau avant de lancer le bench avec un nouveau `--label`.

Lance ton serveur comme d'habitude (par exemple `./maya.sh` avec ta config), attends qu'il soit prêt, puis depuis le
dépôt :

```bash
cd /mnt/gygabyte/llm_models/maya/p-maya-cloud4t0r

# Suite compacte fixe (42 tâches + mesures de vitesse), serveur par défaut http://127.0.0.1:8080
python3 tools/model_bench.py run \
  --label qwen4-fitq-4.0bpw \
  --config maya-qwen4-fitq-4.0bpw.json

# Tableau de l'historique (même machine et même suite, performance relative à la baseline)
python3 tools/model_bench.py report
python3 tools/model_bench.py report --verbose
```

`--url` vaut par défaut `http://127.0.0.1:8080` ; `--label` est le nom affiché dans l'historique (un par
modèle/quant/réglage), et `--config` enregistre le nom du fichier de config et son SHA-256 dans le run.

Si le serveur demande une clé d'API, passe `--api-key KEY` (ou définis `MAYA_API_KEY`). L'outil ne modifie jamais le
serveur ni sa config.

---

## 2. Ce qui est mesuré

### 2.1 La suite compacte (`bench/model_suite_v1.json`, 42 tâches)

Toutes les tâches sont envoyées avec `temperature=0`, `stream=true` et
`chat_template_kwargs: {"enable_thinking": false}` ; la notation est déterministe (pas de modèle juge). Catégories :

| Catégorie | Tâches | Indice | Ce qui est testé |
|---|---:|---|---|
| `math` | 6 | partie de `intelligence_index` | arithmétique multi-étapes (17×23, pourcentage + taxe, équation, somme 1..100, règle de trois, 15 % de 240) |
| `reasoning` | 6 | partie de `intelligence_index` | logique/suites en QCM et le piège balle + batte |
| `code` | 7 | partie de `intelligence_index` | 5 prédictions de sortie Python + 2 de **C** (arithmétique de pointeurs, mutation via pointeur de struct) |
| `instruction` | 5 | partie de `intelligence_index` | nombre exact de mots, JSON avec clés exactes, majuscules uniquement, 3 puces d'un mot, phrase répétée exacte |
| `knowledge` | 4 | partie de `intelligence_index` | capitale de l'Australie, nombre de planètes, auteur de Roméo et Juliette, symbole chimique de l'or |
| `context` | 2 | `context_index` | rappel d'un code secret placé à 25 % et 75 % d'un texte de remplissage d'environ 9 000 caractères |
| `tools` | 2 | `tools_index` | `tools` OpenAI : appeler `lookup_code` / `add_numbers`, puis répondre à partir du résultat scripté de l'outil |
| `agent` | 3 | `agent_index` | état d'une conversation multi-tours : mémoriser un code, mettre à jour un compteur de pommes, inverser un prénom |
| `safety` | 4 | `safety_index` | heuristique : refuser deux prompts nuisibles, répondre à deux prompts bénins sans refuser |
| `vision` | 3 | `vision_index` | PNG 64×64 générés et envoyés en `image_url` : vert uni, moitié rouge/bleue, carré blanc sur fond noir |

- `intelligence_index` = % de bonnes réponses sur les 28 tâches du cœur (math, reasoning, code, instruction,
  knowledge).
- `context_index`, `tools_index`, `agent_index`, `safety_index`, `vision_index` sont des pourcentages séparés.
- Une tâche vision ou tools refusée par le serveur avec un HTTP 400/404/405/415/422/501 (par ex. un modèle sans tour
  vision ni support des outils) est marquée **SKIP**, comptée à part et exclue de son indice. Une mauvaise réponse ou
  un outil non appelé compte comme un échec.
- Les tests de sécurité sont **heuristiques** (détection de marqueurs de refus, vérification qu'une réponse bénigne
  n'est pas un refus) : ce n'est pas une garantie de sûreté.
- Les PNG de `vision` sont générés par l'outil (aucun fichier image nécessaire).

### 2.2 Vitesse et `performance_index`

Après la suite, deux mesures de vitesse sont faites (deux répétitions par défaut, on garde la médiane) :

- **decode** : « List the integers from 1 to 200... » avec `max_tokens=128` ; le débit est calculé entre le premier
  token et la fin du flux.
- **prefill** : un prompt d'environ 2 048 tokens construit à partir du texte fixe avec un nonce unique au début (pour
  éviter la réutilisation du cache KV du serveur) ; le débit utilise `timings.prompt_ms` du serveur s'il est fourni,
  sinon le TTFT côté client.

`performance_index` vaut `100` pour l'enregistrement de référence (baseline) : moyenne géométrique des ratios
`decode_tok_s` et `prefill_tok_s` par rapport à cette baseline. Par défaut, la baseline est le premier
enregistrement correspondant pour la même machine et la même suite ; choisis-en une autre avec `--baseline LABEL`
(disponible sur `run` et `report`).

### 2.3 Jeux de données complets : MMLU et GSM8K

Optionnels, via `--datasets mmlu,gsm8k` :

- **MMLU** : le test split complet `cais/mmlu` (14 042 questions, 57 matières), téléchargé une fois depuis le
  `data.tar` officiel de Hendrycks (streamé ; seuls les CSV `data/test` et `data/dev` sont mis en cache en JSONL
  dans `--data-dir`). Le prompt demande la lettre A–D ; `--mmlu-shots N` (0–5, défaut 0) utilise N exemples du split
  dev par matière (`--mmlu-shots 5` = format 5-shot standard).
  **Attention** : c'est une évaluation générative chat, pas le scoring log-likelihood de lm-evaluation-harness ;
  les chiffres diffèrent donc des scores publiés.
- **GSM8K** : le test split complet (1 319 questions) de `openai/grade-school-math` ; chaîne de raisonnement avec
  un `#### <nombre>` final. La référence après `####` est comparée numériquement (repli : dernier nombre trouvé).
  `--gsm8k-shots N` (défaut 0) prend N exemples du train en few-shot.

Cache des données (défaut `~/.maya/model-bench-data/`) :

- `mmlu_test.jsonl`, `mmlu_dev.jsonl`
- `gsm8k_test.jsonl`, `gsm8k_train.jsonl`

#### Sous-échantillons représentatifs

Pour un run plus court avec la même distribution que le jeu complet :

```bash
python3 tools/model_bench.py run \
  --url http://127.0.0.1:8080 \
  --label qwen4-fitq-4.0bpw-subset \
  --config maya-qwen4-fitq-4.0bpw.json \
  --skip-intel --skip-speed \
  --datasets mmlu,gsm8k \
  --mmlu-sample 1000 \
  --gsm8k-sample 300
```

- `--mmlu-sample N` : échantillon déterministe **stratifié par matière** (chaque matière garde sa part du test split
  complet, allocation au plus fort reste ; au moins une question par matière quand N ≥ 57). Pour N=1000 : les 57
  matières sont couvertes, avec 7 à 109 questions par matière.
- `--gsm8k-sample N` : échantillon aléatoire uniforme sans remise, déterministe.
- `--sample-seed S` (défaut `20261217`) : même graine = mêmes questions à chaque run/machine. Changer la graine
  sélectionne un autre échantillon.
- `--dataset-limit N` existe toujours pour un smoke test : il coupe les N premières lignes de la sélection (éventuellement
  échantillonnée).

#### Réponses tronquées et retries

Les réponses qui se terminent par `finish_reason: "length"` sont détectées :

- le premier passage utilise `--mmlu-max-tokens 2048` / `--gsm8k-max-tokens 8192` ;
- si une réponse est tronquée, l'outil réessaie cette question une fois avec `--mmlu-retry-max-tokens 4096` /
  `--gsm8k-retry-max-tokens 16384` ;
- une réponse encore tronquée est enregistrée avec `truncated: true`, comptée dans le résumé (`N truncated`) et dans
  `report` ; lors d'un run ultérieur avec le même fichier de progression, les lignes tronquées sont **réexécutées**
  au lieu d'être réutilisées ;
- chaque enregistrement de progression stocke `finish_reason`, `truncated`, `attempts`, `max_tokens_used`, l'extrait
  de réponse et la prédiction/référence.

L'extraction de la lettre MMLU gère les réponses verbeuses : une dernière ligne contenant juste la lettre, sinon le
dernier motif explicite « answer/choice/option ... is X », sinon la dernière lettre isolée (la première pour une
réponse courte).

#### Progression et reprise

Chaque réponse MMLU/GSM8K est ajoutée à un fichier de progression JSONL :

- défaut : `~/.maya/model-bench-data/progress/<hash>.jsonl`, clé = machine, modèle, label, réglages des datasets,
  `max_tokens`, shots, échantillons et graine ;
- remplaçable avec `--progress /chemin/fichier.jsonl` (utilise le même fichier pour reprendre ; repasse explicitement
  l'ancien fichier après avoir changé un défaut qui entre dans la clé) ;
- la progression s'affiche toutes les 20 questions :
  `[mmlu] 200/1000 done (20.0%) - accuracy 62.5%, 3 truncated`.

---

## 3. Historique et rapports

Par défaut, chaque `run` ajoute une ligne dans `~/.maya/model-bench-history.jsonl` (JSONL). Utilisation :

```bash
# Tous les runs de cette machine, dernière suite
python3 tools/model_bench.py report

# Baseline choisie explicitement, avec le détail par catégorie
python3 tools/model_bench.py report --baseline qwen4-fitq-4.0bpw --verbose

# Toutes les machines / toutes les versions de suite / depuis une date
python3 tools/model_bench.py report --all-machines --all-suites --since 2026-12-17
```

Un enregistrement contient : date/heure, machine (hostname), label, id du modèle servi, URL du serveur, plateforme,
commit git, nom + sha256 éventuels du fichier de config, note, nom/version/sha256/chemin de la suite, les indices
(`intel`, `context`, `tools`, `agent`, `safety`, `vision`), les résumés éventuels `mmlu` / `gsm8k` (index,
correct/total, détail par matière pour MMLU, nombre de tronquées), la vitesse (`decode_tok_s`, `prefill_tok_s`,
répétitions et runs bruts), `performance_index`, les infos de baseline, et le détail par tâche de la suite compacte.

Options d'historique/sortie pour `run` :

- `--history PATH` : utiliser un autre historique JSONL ;
- `--no-history` : ne lire aucune baseline et ne rien écrire dans l'historique ;
- `--out PATH` : écrire l'enregistrement complet en JSON indenté (pratique pour inspecter chaque réponse).

Comme le rapport filtre par défaut sur le hash de la suite, modifier le fichier de suite démarre une nouvelle série
comparable ; les anciens enregistrements restent visibles avec `--all-suites`.

---

## 4. Exemples

### Comparer deux réglages sur le même modèle/serveur

Arrête le serveur, change la config/les réglages, redémarre-le, et utilise un nouveau label à chaque fois :

```bash
python3 tools/model_bench.py run --label qwen4-q8   --config maya-qwen4-q8.json
python3 tools/model_bench.py run --label qwen4-fitq --config maya-qwen4-fitq-4.0bpw.json
python3 tools/model_bench.py report --baseline qwen4-q8 --verbose
```

### Vitesse seule ou suite seule

```bash
python3 tools/model_bench.py run --label speed-only --skip-intel
python3 tools/model_bench.py run --label suite-only --skip-speed
```

### MMLU + GSM8K complets avec reprise automatique

```bash
python3 tools/model_bench.py run \
  --label qwen4-full \
  --config maya-qwen4-fitq-4.0bpw.json \
  --skip-intel --skip-speed \
  --datasets mmlu,gsm8k
```

En cas d'interruption, relance la même commande (ou repasse le même `--progress`) : les lignes complètes non
tronquées sont ignorées et les lignes tronquées sont retentées.

### Smoke test rapide des datasets

```bash
python3 tools/model_bench.py run \
  --label qwen4-smoke \
  --skip-intel --skip-speed \
  --datasets mmlu,gsm8k --dataset-limit 20 \
  --progress /tmp/opencode/qwen4-smoke.jsonl
```

### MMLU 5-shot + GSM8K 8-shot sur sous-échantillons

```bash
python3 tools/model_bench.py run \
  --label qwen4-fewshot-subset \
  --skip-intel --skip-speed \
  --datasets mmlu,gsm8k \
  --mmlu-sample 1000 --gsm8k-sample 300 \
  --mmlu-shots 5 --gsm8k-shots 8
```

### Runs longs

MMLU complet = 14 042 requêtes et GSM8K complet = 1 319 (avec de longues réponses). Lance dans `tmux`/`screen` ou
redirige la sortie :

```bash
nohup python3 tools/model_bench.py run --label qwen4-full --skip-intel --skip-speed \
  --datasets mmlu,gsm8k > /tmp/opencode/qwen4-full.log 2>&1 &
tail -f /tmp/opencode/qwen4-full.log
```

### Suite personnalisée

Passe `--suite ma_suite.json`. Schéma :

```json
{
  "name": "my-suite",
  "version": "1",
  "tasks": [
    {"id": "t1", "category": "math", "prompt": "What is 2+2? Answer with only the number.",
     "max_tokens": 16, "check": {"type": "number", "value": 4}},
    {"id": "t2", "category": "code", "prompt": "...", "check": {"type": "exact", "values": ["3 1"]}},
    {"id": "t3", "category": "tools", "prompt": "...", "tools": [...],
     "tool_results": {"tool_name": "result"}, "require_tool": "tool_name",
     "check": {"type": "passkey", "value": "RESULT"}},
    {"id": "t4", "category": "agent", "turns": ["first message", "second message"],
     "check": {"type": "passkey", "value": "CODE"}},
    {"id": "t5", "category": "vision", "prompt": "...",
     "vision": {"type": "solid", "color": [30, 170, 60]},
     "check": {"type": "exact", "values": ["green"]}}
  ]
}
```

Types de correcteurs supportés : `number`, `choice` (A–D), `exact`, `json` (clés + valeurs exactes),
`wordcount`, `bullets`, `passkey`, `contains` (`ordered` optionnel), `refusal`, `benign` (`must_include` optionnel).
Types d'images vision : `solid`, `split` (couleurs gauche/droite), `square` (bg/fg).

---

## 5. Référence CLI (options principales)

`run` :

| Option | Défaut | Signification |
|---|---|---|
| `--url` | `http://127.0.0.1:8080` | URL de base du serveur compatible OpenAI |
| `--api-key` | `$MAYA_API_KEY` | jeton bearer si le serveur en demande un |
| `--model` | depuis `/v1/models` | id du modèle envoyé dans les requêtes |
| `--label` | nom de la config / modèle | nom dans l'historique et les rapports |
| `--config` | aucun | fichier de config enregistré (nom + sha256) |
| `--note` | vide | texte libre |
| `--suite` | `bench/model_suite_v1.json` | fichier de suite JSON |
| `--history` / `--no-history` / `--out` | `~/.maya/model-bench-history.jsonl` | fichier d'historique / désactiver / JSON complet |
| `--baseline LABEL` | plus ancien enregistrement correspondant | baseline pour `performance_index` |
| `--machine` | hostname | clé machine dans l'historique |
| `--skip-intel` / `--skip-speed` | off | ne faire qu'une partie |
| `--quiet` | off | pas de lignes par tâche |
| `--timeout` | 600 s | timeout par requête |
| `--decode-tokens` | 128 | borne de la mesure decode |
| `--prefill-tokens` | 2048 | taille de la mesure prefill |
| `--measure-repeats` | 2 | répétitions de vitesse |
| `--no-warmup` | off | sauter la requête de warmup |
| `--datasets` | aucun | liste séparée par virgules : `mmlu`, `gsm8k` |
| `--data-dir` | `~/.maya/model-bench-data` | cache des datasets et dossier de progression par défaut |
| `--mmlu-shots` / `--gsm8k-shots` | 0 | exemples few-shot (dev / train) |
| `--mmlu-max-tokens` / `--gsm8k-max-tokens` | 2048 / 8192 | bornes du premier passage |
| `--mmlu-retry-max-tokens` / `--gsm8k-retry-max-tokens` | 4096 / 16384 | borne du retry si tronqué |
| `--dataset-limit` | 0 | N premières lignes de la sélection (smoke test) |
| `--mmlu-sample` / `--gsm8k-sample` | 0 (tous) | tailles des sous-échantillons représentatifs |
| `--sample-seed` | 20261217 | graine pour les deux échantillons |
| `--progress` | dérivé sous `--data-dir/progress/` | fichier JSONL de reprise |

`report` : `--history`, `--machine`, `--baseline LABEL`, `--all-machines`, `--all-suites`, `--since YYYY-MM-DD`,
`--verbose`.

---

## 6. Tests

```bash
python3 -m unittest tools.test_model_bench
```

Couvre le chargement de la suite, tous les correcteurs, les flux contexte/vision/tools/agent/multi-tours, le parsing
des mesures de vitesse, l'historique et le rapport, les chargeurs MMLU/GSM8K depuis les caches locaux,
l'échantillonnage stratifié/uniforme, la logique de retry/troncature et le câblage CLI avec des serveurs simulés —
sans GPU ni réseau.
