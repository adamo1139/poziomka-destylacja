# OPRD-Bridge: Bielik → Poziomka

Destylacja reprezentacji on-policy przez zamrożony most niskiego rzędu,
według [arXiv 2606.06021 **v4**](https://arxiv.org/abs/2606.06021v4) (par. 3.3, alg. 1).
Bielik i Poziomka mają wspólny tokenizer APT4, więc pozycje tokenów pokrywają się 1:1
i nie ma retokenizacji. Różni je tylko architektura (dense vs MoE, głębokość, szerokość).

Modele i wyniki leżą w `/media/adamo/21c5549f-7ee2-497f-9c44-8fec44fce4ba/projects/OPRD`.

## Etap 1: budowa mostu (oba modele zamrożone)

Kroki są pisane pod jedno GPU 16 GB, z jednym modelem na przebieg.

```bash
OPRD=/media/adamo/21c5549f-7ee2-497f-9c44-8fec44fce4ba/projects/OPRD
T=$OPRD/<bielik>; S=$OPRD/<poziomka>; W=$OPRD/bridge-<para>

# 1. prompty z polskie-sprawy-v8-jakosc50 (rozmowa ucięta przed losową turą użytkownika)
python3 prompts.py --out $OPRD/prompts-v8-jakosc50-2k.jsonl --n 2000   # domyślnie OPRD/polskie-sprawy-v8-jakosc50/sft.jsonl

# 2. rollouty ucznia na SGLangu (POZIOMKA_BASE_URL albo --base-url), t=1.0 jak w paperze
python3 rollouts.py --prompts $OPRD/prompts-v8-jakosc50-2k.jsonl --tokenizer $S --out $W/rollouts.jsonl

# 3. most
A="--teacher $T --student $S --rollouts $W/rollouts.jsonl --work $W"
python3 bridge.py teacher-pca $A        # mu_T, baza PCA (<= 16 384 wierszy / warstwę)
python3 bridge.py teacher-project $A    # z_T = P_T (h_T - mu_T) na dysk
python3 bridge.py student-fit $A        # P_S (ridge LS), kosinus na val dla każdej rangi
```

Wynikiem jest `bridge.pt`, czyli P_T, mu_T i P_S dla każdej warstwy ucznia w randze `r_max`.
Most rangi r to pierwsze r wierszy. Do tego `report.md`/`report.json` z krzywą kosinus vs ranga
(odpowiednik rys. 12 w paperze) i rozbiciem na warstwy.

Jeśli nauczyciel w bf16 nie mieści się na karcie, jest `--teacher-8bit`.

### Różnice względem paperu

- **P_S w postaci zamkniętej** (ridge) zamiast 20 epok Adama. Funkcja celu jest ta sama
  (równ. 13), ale dostajemy dokładne minimum i jedno rozwiązanie dla wszystkich rang naraz.
- **Stany z hooków na wyjściach bloków.** HF `hidden_states[-1]` ma już nałożony końcowy norm.
- **Prompt nauczyciela jego własnym szablonem** (`--teacher-template own`). Paper podaje obu
  modelom te same `input_ids`, co odpowiada opcji `student`. Tokeny odpowiedzi są identyczne
  w obu wariantach.
- **Nadzorowane są wszystkie tokeny odpowiedzi** (`--positions all`). Paper używa last-k=2000,
  ale tam chodziło o długie CoT matematyczne.

### Kontrole kosinusa

`python3 bridge.py controls <te same argumenty>` porównuje most z przemieszanymi parami,
liniową mapą z embeddingu tokenu i tablicą średniego `z_T` dla id tokenu. Wyniki trafiają do
`controls.md`. Dla pary instruktor 7B → bieg15 przy r=8: most 0.920, sama leksyka ~0.71.
Warstwa 0 jest czysto leksykalna.

## Etap 2: destylacja on-policy (`train.py`)

Krok wygląda tak:

1. Uczeń generuje rollouty na SGLangu (`/generate`, t=1.0, tokeny i logproby polityki).
2. `teacher_server.py` zwraca rzuty `P_T (h_T − mu_T)` i logproby tokenów odpowiedzi.
3. Wszystkie rangi FSDP liczą stratę z równ. 14–15 (L2-norm rzutów, MSE, warstwy 1–15) i robią krok AdamW.
4. Wagi są zbierane kolejno z shardów FSDP w BF16 i przesyłane przez osobną grupę
   NCCL do SGLanga (`/update_weights_from_distributed`, `flattened_bucket`).
   Synchronizacja nie używa pliku, CPU stagingu całego modelu ani katalogu `sync`.

Most, router MoE, końcowy norm i LM head są zamrożone. Metryka to KL(uczeń ‖ nauczyciel)
na rolloutach ucznia (k1, k3). Jest liczona na każdym kroku i co `--eval-every` na 200 promptach val.

`moe_fast.py` łączy 128 ekspertów w jeden tensor i liczy je przez grouped GEMM. Jest ok. 11.5×
szybszy w fwd+bwd niż remote code (test: `test_moe_fast.py`). Różnice są na poziomie bf16,
a eksport do kluczy per ekspert jest bezstratny.

Rig: `run_stage2_rig.sh [argumenty train.py]`. GPU0 to SGLang, GPU1 nauczyciel, GPU2–7 trening.
Lokalnie można przetestować samą mechanikę: `teacher_server.py --dump`, a potem
`train.py --offline-cache ... --train-layers 15 --no-sync`.

### Batch 256, pamięć i synchronizacja bez dysku

Trening 250 kroków: `--lr 1e-5 --warmup 0.03 --lr-schedule constant`.
Pierwsze 7 aktualizacji rozgrzewa LR, potem pozostaje `1e-5`, bez decay.
Metryka `train/lr` podaje LR faktycznie użyty w aktualizacji, nie następny.

`--rolling-save-every 10` zapisuje same wagi do `rolling/step_XXXXX`.
`rolling/latest` wskazuje najnowszy ukończony zapis. Nowy katalog jest publikowany
po zakończeniu eksportu, dopiero potem usuwany jest poprzedni; przerwany zapis
nie usuwa poprzedniego kompletnego checkpointu. Chwilowo mieszczą się dwa eksporty.
`--save-every 85 --keep-checkpoints 0` zachowuje stałe eksporty w głównym katalogu
runu: dla 250 kroków są to 85, 170 oraz końcowy 250. Retencja rolling ich nie dotyka.
W obu rodzajach eksportu routery (`.mlp.gate.*`) mają FP32, pozostałe wagi BF16.
Nie zapisujemy stanów AdamW, schedulera ani RNG; nie jest to dokładne wznowienie.
Każdy eksport ma około 8 GB. `--rolling-save-every 0` wyłącza zapis tymczasowy.

W&B: sekcja `charts/` zawiera zbiorcze wykresy straty Bridge, gradientu, LR,
podobieństwa wszystkich warstw, KL train/eval, długości i ucięć odpowiedzi,
czasów etapów, synchronizacji, VRAM i tok/s. Aktualizuje się po pierwszym kroku,
przy ewaluacji i na końcu; zwykłe skalary `train/` nadal trafiają co krok.
Wspólna oś to `optimizer_step`, także dla rzadszej ewaluacji.
Jak w OPRD Zakręconej Sroki, `generated_tok_s` to tokeny odpowiedzi na czas kroku
(generowanie + nauczyciel + trening + sync, bez ewaluacji i checkpointu),
a `rollout_tok_s` dzieli przez samo generowanie. `t_generate` i `t_teacher`
są mierzone osobno. Wykresy działają dla nowych przebiegów, nie dopisują danych
do zakończonych runów.

Domyślny `--global-batch-size` to **256 odpowiedzi na krok**, `--samples 1`.
Przy `--samples 2` oznacza to 128 promptów po dwie odpowiedzi. Alternatywny
`--prompts-per-step` zachowano dla wcześniejszych komend; konflikt z globalnym
batchem kończy się błędem. Ewaluacja nie wchodzi do batcha treningowego.

W układzie 1 GPU rollout + 1 GPU nauczyciel + 6 GPU trening nie ma ośmiu rang
optymalizatora. 256 odpowiedzi daje **42–43 odpowiedzi na rangę**, akumulowane
przed jednym krokiem AdamW. `--micro-sequences 1` ogranicza jednoczesny forward,
a `--micro-tokens` ogranicza padding. Puste rangi wykonują mikrobatch o zerowej
wadze; normalizacja nadal odpowiada średniej po wszystkich tokenach odpowiedzi.

SGLang otrzymuje cały batch, kolejkuje żądania i przetwarza do **128 równocześnie**
(`SG_CONCURRENCY=128`, także rozmiar CUDA Graphs). `SG_MEM_FRACTION=0.75`
zostawia większy zapas na grafy i transfer wag. `SG_CONTEXT_LENGTH=4096` musi
obejmować `--max-seq-len`. Budżet nauczyciela z paddingiem wynosi `TEACHER_BATCH_TOKENS=16384`. Te zmienne można nadpisać przed startem.

Trening domyślnie używa checkpointingu gradientów, AdamW `foreach=False`,
reshardowania także korzenia FSDP i bez dodatkowego prefetchu warstw.
`--moe-chunk-tokens 256` dzieli obliczenia ekspertów na mniejsze porcje,
z osobnym niereentrantowym checkpointem każdej porcji. Sam podział GEMM nie
wystarczał: autograd przechowywał aktywacje top-32 wszystkich porcji aż do
backward, także przy odtwarzaniu całej warstwy. Teraz odtwarza je porcjami.
Test CPU porównuje forward i wszystkie gradienty, także przy zagnieżdżeniu
w checkpoincie warstwy, oraz sprawdza spadek pamięci zapisanych aktywacji.
Nie zastępuje to pomiaru VRAM pełnego treningu FSDP na riggu.
Nie skraca sekwencji ani
nie zmienia globalnego batcha; może zwiększyć koszt obliczeń.

Launcher ustawia tylko procesom treningu
`TRAIN_ALLOC_CONF=backend:native,expandable_segments:True` (można nadpisać).
Rozszerzalne segmenty ograniczają fragmentację przy zmiennych długościach
sekwencji. Nie zmienia to `NCCL_CUMEM_ENABLE=0` ani ustawień allocatora SGLanga.
`train/alloc_retries_max` i panel `charts/allocation_retries` pokazują maksymalną
liczbę ponowień alokacji na rangę w danym kroku; celem jest zero. Nie jest to
gwarancja braku OOM dla dowolnego batcha.

`weight_sync.py` konwertuje lokalne shardy do BF16 **przed** all-gather.
W pamięci znajduje się jeden pełny tensor źródłowy, nie pełne FP32 wagi modelu.
Eksperci są przekazywani pod oryginalnymi nazwami HF w porcjach do
`--sync-bucket-mb 64` MiB (pojedynczy większy tensor, np. embedding, jest niepodzielny).
Bufor odbiornika może zajmować około dwukrotności porcji podczas spłaszczania.
Współrzędne aktualizacji idą przez HTTP, dane tensorów wyłącznie przez NCCL.
Przesyłamy również zamrożone parametry i bufory. KV cache jest czyszczony po
zakończeniu całej aktualizacji; w trakcie nie wykonujemy generowania.
Błąd częściowej aktualizacji przerywa trening. Port grupy jest przydzielany
automatycznie (`--sync-port 0`). Obsługiwany jest jeden lokalny serwer z TP=1.

Preflight sprawdza API SGLanga oraz format bajtowy `FlattenedTensorBucket`
(`supports_multi_dtypes`). Nie wymaga instalacji SGLanga w venv treningowym.
W metrykach są `t_sync_gather`, `t_sync_send`, `sync_gib`, `sequences`,
`microbatches_per_rank` i maksymalne po rangach `peak_allocated_gib` /
`peak_reserved_gib`. Zapas pamięci i rzeczywistą szybkość trzeba zmierzyć na riggu.

### Kontrola przed startem i monitoring

Launcher wywołuje `preflight.py`: sprawdza pliki wag, most, tokenizer, konstrukcję
remote code z zainstalowanym Transformers, osiem GPU, forward/backward `grouped_mm`
oraz rejestrację BailingMoeV2 w osobnym interpreterze SGLanga. `PY` wskazuje
środowisko treningu/nauczyciela, `SGLANG_PY` środowisko serwowania. Nie trzeba
instalować SGLanga w środowisku treningowym. `CUDA_HOME_SGLANG` jest opcjonalne;
launcher nie wymusza już lokalnej ścieżki CUDA 12.8. Porty można ustawić przez
`SG_PORT` i `TEACHER_PORT`; zajęty port przerywa start.

Rigga wymaga `NCCL_SHM_DISABLE=1` i `NCCL_P2P_LEVEL=SYS`; launcher ustawia je
jawnie. Ustawia też `NCCL_CUMEM_ENABLE=0` dla trenera i serwera, zgodnie
z ustawieniem SGLanga. Usuwa to zaobserwowaną różnicę trybu alokacji: trener
używał `P2P/CUMEM`, podczas gdy serwer miał cuMem wyłączone i zgłaszał
`invalid argument` przy inicjalizacji komunikatora aktualizacji wag. P2P
pozostaje włączone. Ustawienia są przekazywane
jawnie dla wszystkich uruchamianych procesów. To konfiguracja tego hosta,
nie uniwersalne zalecenie dla innych maszyn. Trener inicjalizuje NCCL na wybranym
GPU i sprawdza `all_reduce` przed ładowaniem modelu oraz ewaluacją.
Domyślna grupa NCCL jest tworzona **bez `device_id`**, po `set_device`.
Przekazanie `device_id` włącza automatyczne `ncclCommSplit` także przy budowie
osobnej grupy aktualizacji wag. Wtedy rank 0 czeka na pozostałe rangi FSDP,
które nie uczestniczą w transferze do SGLanga. Kod odrzuca tę konfigurację
przed otwarciem grupy serwera. Przed ewaluacją wykonuje `SYNC PROBE`: przesłanie
niezmienionego końcowego normu i wyczyszczenie KV. Komunikat `SYNC PROBE OK`
potwierdza rzeczywisty transfer, a nie samo utworzenie obiektu grupy.

Launcher odczytuje faktycznie załadowaną bibliotekę NCCL trenera z `/proc/self/maps`
(`nccl_runtime.py`) i ustawia `OPRD_NCCL_LIBRARY`. Wrapper SGLanga ładuje ten sam
plik przez `LD_PRELOAD`, zachowując pozostałe biblioteki CUDA swojego środowiska.
Przed preflight oba interpretery muszą potwierdzić tę samą bibliotekę dostarczającą
symbole NCCL (`dladdr`), a wersja runtime pochodzi z `ncclGetVersion`.
`torch.cuda.nccl.version()` opisuje wersję kompilacji PyTorch i jest wyświetlana
osobno. SGLang może dodatkowo mapować plik ze swojego wheel; samo to nie jest
błędem, jeśli symbole globalne wskazują bibliotekę trenera.
Błąd importu lub inna biblioteka przerywa start. Nie instaluje to pakietów ani
nie modyfikuje współdzielonych środowisk. Usuwa różnicę NCCL 2.30.7 / 2.28.9
zaobserwowaną przy zawieszeniu obu stron w `bootstrapInit`; ostatecznym testem
komunikacji pozostaje `SYNC PROBE OK` na riggu.

`with_cuda_libs.sh` dodaje katalogi bibliotek wheel NVIDIA i `torch/lib` z
interpretera SGLanga do `LD_LIBRARY_PATH` wyłącznie jego procesu. Dotyczy to
zarówno preflight, jak i serwera; usuwa problem niewidocznej `libnvrtc.so.13`,
jeśli biblioteka jest już zainstalowana w tym środowisku. Nie instaluje bibliotek
i nie zmienia środowiska treningowego. Jeśli import nadal zgłasza brak NVRTC,
trzeba sprawdzić, czy odpowiedni pakiet NVIDIA jest faktycznie zainstalowany.
Preflight importuje `sgl_kernel` przed rejestrem modeli, aby błąd nie powtarzał
się dla każdej architektury.

Remote code tego checkpointu importuje `is_torch_fx_available`, usunięte
w Transformers 5. `setup_train_env.sh` tworzy osobny `$OPRD/.venv-train`
z Transformers 4.57.3, tokenizers 0.22.1 i huggingface-hub 0.36.0. Resztę
bibliotek (w tym Torch i W&B) udostępnia przez plik `.pth` z istniejącego
venv wskazanego przez `BASE_TRAIN_PY`. Nie kopiuje PyTorcha ani nie zmienia
bazowego venv. Nowe środowisko zależy od zachowania bazowego katalogu;
aktualizacja bazowych pakietów wymaga ponownego testu zgodności.

Nowa normalizacja kompensuje uśrednianie gradientów przez FSDP. Rollouty,
ewaluacja i aktualizacja serwera używają grupy sterującej Gloo (CPU, domyślnie
120 minut timeoutu), zamiast czekać na długie operacje w kolektywach NCCL.

`--max-seq-len` ogranicza prompt wraz z odpowiedzią. Prompty niemieszczące się
w budżecie `max-seq-len - max-new-tokens` są pomijane, z podaniem liczby na starcie.
`--micro-tokens` musi być co najmniej tak duże jak `--max-seq-len` i jest twardym
limitem. Skrócenie limitów zmienia zbiór używanych promptów; mały limit w teście
uruchomienia nie jest konfiguracją końcowego eksperymentu.

W&B włącza `--wandb-project poziomka-oprd-bridge`, opcjonalnie `--wandb-entity`,
`--wandb-name` i `--wandb-mode offline`. Loguje konfigurację, loss, kosinusy
poszczególnych warstw, KL train/val, długości, truncation, gradient norm,
obciążenie ekspertów i czasy. Metryki train i eval mają wspólną oś `optimizer_step`.
Logowanie odbywa się tylko na randze 0; wagi modeli i treści rozmów nie są
wysyłane jako artefakty. Lokalny `metrics.jsonl` pozostaje dostępny.

`--keep-checkpoints 2` zachowuje dwa ostatnie ukończone eksporty HF (0 = wszystkie).
Nowy checkpoint zapisuje się przed usunięciem starego: chwilowo potrzeba miejsca
na trzy eksporty. Synchronizacja nie zajmuje miejsca na dysku. Checkpointy
zawierają wagi do inferencji, **nie stan optymalizatora do wznowienia treningu**.
Każde uruchomienie wymaga nowego `OUT`; wznowienie nie jest zaimplementowane.

Przykład krótkiego testu po ustawieniu ścieżek i interpreterów w `env.sh`:

```bash
source /media/nvme_2tb/maked/poziomka_oprd_bridge/env.sh
export OUT="$OPRD/runs/smoke-$(date +%Y%m%d-%H%M%S)"
export CODE="$OPRD/repo/oprd_bridge"
bash "$CODE/run_stage2_rig.sh" \
  --steps 3 --global-batch-size 256 --samples 1 \
  --max-new-tokens 256 --max-seq-len 2048 --micro-tokens 2048 \
  --grad-ckpt --eval-n 4 --eval-every 3 --save-every 3 --keep-checkpoints 1 \
  --wandb-project poziomka-oprd-bridge --wandb-name "$(basename "$OUT")"
```

Test obejmuje generowanie, nauczyciela, FSDP, synchronizację nowych wag do SGLanga,
ewaluację i eksport. Dopiero jego wynik potwierdza zgodność całego stosu na riggu.
Testy lokalne: `python -m unittest discover -s oprd_bridge -p test_training_utils.py -v`.
Testy transferu i gradientów MoE: `python -m unittest discover -s oprd_bridge -p test_weight_sync.py -v`.
Test transferu CPU uruchamia dwie rangi Gloo i lokalny TCPStore; potrzebuje
uprawnień do połączeń lokalnych. Nie zastępuje testu NCCL i SGLanga na riggu.

## Sampled-token OPD: naprawa checkpointu Bridge-250

`run_opd_repair_rig.sh` ustawia `--objective sampled-opd` i zaczyna od
`$OPRD/runs/train250-20261224-010955/step_00250` (nadpisanie: `REPAIR_STUDENT`).
Nowy katalog `OUT` i nowy optimizer; checkpoint wejsciowy pozostaje nietkniety.

Kazdy krok generuje swieze odpowiedzi aktualnego ucznia w SGLang, a Instruktor
ocenia prawdopodobienstwo **tych samych wylosowanych tokenow** w tych samych
prefiksach. Minimalizujemy tokenowa srednia
`stop_gradient(logq_rollout - logp_teacher) * logq_current`.
Jeden batch to jedna aktualizacja, bez ponownego uzycia rolloutow, PPO,
argmax nauczyciela, cache off-policy ani straty Bridge. Temperatura 1, top-p 1.
To tokenowy estymator policy-gradient, a nie pelne KL po slowniku.

Trenowane sa backbone, final norm i LM head; router pozostaje zamrozony.
Glowa jest shardowana FSDP, a logits liczone z checkpointingiem w kawalkach po
128 tokenow odpowiedzi, zamiast trzymania batch × sekwencja × slownik.
Zapis wag nadal BF16, router FP32, bez stanow optimizera.

W&B: `train/opd_surrogate` moze byc ujemne i samo nie jest KL.
`train/student_nll`, `train/teacher_nll` i
`train/train_rollout_logp_abs_diff` pokazuja logproby oraz rozjazd trenera i
serwera. KL treningowe pochodzi z rolloutow przed aktualizacja; eval jest po
synchronizacji wag. Ocena downstream pozostaje kryterium naprawy modelu.

Testy CPU sprawdzaja oczekiwany gradient reverse KL dla pojedynczego prefiksu,
zgodnosc gradientow chunkowanej glowy, maskowanie/shift tokenow i format serwera.
Sciezka OPD z FSDP wymaga smoke testu na GPU przed dluzszym treningiem.
Przyklad (na riggu, po `git pull`):

```bash
source /media/nvme_2tb/maked/poziomka_oprd_bridge/env.sh
export CODE="$OPRD/repo/oprd_bridge"
export PY="$OPRD/.venv-train/bin/python"
export SGLANG_PY="$HOME/projects/sglang/bin/python"
export OUT="$OPRD/runs/smoke-opd-repair-$(date +%Y%m%d-%H%M%S)"
bash "$CODE/run_opd_repair_rig.sh" \
  --steps 3 --lr 1e-5 --warmup 0.03 --lr-schedule constant \
  --global-batch-size 256 --samples 1 \
  --max-new-tokens 256 --max-seq-len 2048 \
  --micro-sequences 32 --micro-tokens 65536 \
  --moe-chunk-tokens 256 --opd-logit-chunk 128 --grad-ckpt \
  --eval-n 8 --eval-every 3 \
  --rolling-save-every 0 --save-every 3 --keep-checkpoints 1 \
  --wandb-project poziomka-opd-repair --wandb-name "$(basename "$OUT")"
```


### PowerOPD (domyslny wariant launchera naprawy)

Launcher `run_opd_repair_rig.sh` domyslnie podaje `--opd-reward power --power-alpha 1`.
W `train.py` domyslny reward pozostaje `log-ratio`, zeby zachowac poprzednie wywolania.
PowerOPD stosuje odlaczona od grafu nagrode `p_teacher**alpha - p_rollout**alpha`,
a strata to `-reward * logq_current`, usredniona po tokenach odpowiedzi calego batcha.
Nie dzielimy nagrody przez alpha i nie stosujemy normalizacji ani clippingu nagrod.
Dla alpha=1 to roznica prawdopodobienstw; nagroda miesci sie w [-1, 1].
To inna funkcja wag tokenow, nie nieobciazony estymator gradientu reverse KL.
Zwykle KL nadal logujemy osobno do porownania obu wariantow.

Parametry mozna podac jawnie w powyzszej komendzie:
`--opd-reward power --power-alpha 1` lub `--opd-reward log-ratio` dla kontroli.
Kazdy wariant nalezy uruchamiac z nowym OUT, od tego samego checkpointu 250.
Pozostale parametry (LR 1e-5, warmup i staly LR, batch 256, mikrobatche do 32,
NCCL, BF16 z routerem FP32) pozostaja bez zmian.

W&B zapisuje `reward_min/p05/median/p95/max/mean/std/abs_mean` dla wszystkich
wygenerowanych tokenow batcha oraz wykresy rozkladu i skali nagrody. Wartosci
obliczane sa z logprobow sprzed aktualizacji. Obserwuj tez eval KL, dlugosc i
jakosc odpowiedzi: sam mniejszy gradient nie dowodzi poprawy modelu.

Metoda: https://arxiv.org/abs/2606.17199 ; kod autorow: https://github.com/EIT-NLP/PowerOPD .
Testy CPU obejmuja zakres, znak, odlaczenie nagrod, walidacje alpha, gradienty
chunkowanej glowy i statystyki. GPU/FSDP nadal wymaga trzy-krokowego smoke testu.
