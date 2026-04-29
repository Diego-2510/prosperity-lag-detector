# prosperity-lag-detector

> **Cross-correlation lag analysis for IMC Prosperity price data.**  
> Detects which assets follow other assets with a measurable time delay —  
> fully bidirectional N×N analysis with CCF grids, heatmaps, directed graphs and price overlays.

---

## What it does

In Prosperity markets many products belong to the same family (e.g. `PEBBLES_XS/S/M/L/XL`,  
`MICROCHIP_*`, `GALAXY_SOUNDS_*`). Often one asset moves first and others follow  
with a lag of a few timesteps. Finding these lags lets you:

- **Predict** short-term moves in follower assets from the leader
- **Build stat-arb signals** with well-defined entry timing
- **Rank** which assets are net leaders vs net followers
- **Visualise** the full dependency graph across all products

The tool uses the **Cross-Correlation Function (CCF)** on normalised log-returns  
and tests significance via the 95 % confidence bound ±1.96 / √n.

---

## Modes

| Mode | Flag | Description |
|------|------|-------------|
| **1×N** | `--leader ASSET` | One specific leader vs all others |
| **Auto 1×N** | `--auto_leaders 3` | Top-N variance assets as leaders |
| **N×N** | `--full_matrix` | All pairs in both directions (full analysis) |

---

## Outputs

### 1×N mode
| File | Description |
|------|-------------|
| `ccf_grid_{LEADER}.png` | 3×N CCF bar grid, colour-coded by significance |
| `heatmap_{LEADER}.png` | RdYlGn heatmap of all lags for top-N followers |
| `summary_bar_{LEADER}.png` | Horizontal bar chart of significant followers |
| `overlay_{LEADER}__{FOLLOWER}.png` | Price overlay, leader shifted by best lag |
| `summary_{LEADER}.csv` | Ranked table: follower, best_lag, corr, p-value |

### N×N mode (--full_matrix)
| File | Description |
|------|-------------|
| `full_matrix.csv` | All directed pairs with corr, lag, p-value |
| `net_direction.csv` | Per unordered pair: who leads, how strongly |
| `matrix_heatmap.png` | N×N heatmap of best-lag correlations |
| `lag_heatmap.png` | N×N heatmap of best-lag values (timesteps) |
| `net_direction_bar.png` | Top pairs ranked by lead strength |
| `leader_ranking.png` | Assets ranked by # significant followers |
| `lead_lag_graph.png` | Directed graph: edges = net lead direction |
| `overlay_{LEADER}__{FOLLOWER}.png` | Price overlay for top net pair |

---

## Installation

```bash
git clone https://github.com/Diego-2510/prosperity-lag-detector.git
cd prosperity-lag-detector
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### 1×N – specific leader
```bash
python prosperity_lag_analyzer.py \
  --files prices_round_5_day_2.csv prices_round_5_day_3.csv \
  --leader PEBBLES_XL --max_lag 20 --top_n 9 --out_dir output
```

### 1×N – auto-detect top-3 leaders by variance
```bash
python prosperity_lag_analyzer.py \
  --files prices_round_5_*.csv --auto_leaders 3 --max_lag 15
```

### N×N – full bidirectional matrix
```bash
python prosperity_lag_analyzer.py \
  --files prices_round_5_*.csv --full_matrix --max_lag 15 --out_dir output
```

### N×N with custom graph sensitivity
```bash
python prosperity_lag_analyzer.py \
  --files prices_round_5_*.csv --full_matrix --max_lag 20 --min_strength 0.01
```

---

## CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--files` | `prices_round_*.csv` | Prosperity price CSVs (semicolon-separated) |
| `--leader` | auto | Leader asset name (1×N mode) |
| `--full_matrix` | off | Enable N×N full pairwise analysis |
| `--max_lag` | `20` | Max lag tested in each direction |
| `--top_n` | `9` | Top N followers in CCF grid (1×N mode) |
| `--out_dir` | `output/lag_analysis` | Output directory |
| `--overlay` | best pair | Follower for price-overlay plot |
| `--alpha` | `0.05` | Significance level |
| `--auto_leaders` | `0` | Auto-pick N leaders by return variance |
| `--min_strength` | `0.005` | Min edge weight for directed graph |

---

## Data Format

Standard **Prosperity price CSV** (semicolon-delimited):

```
day;timestamp;product;bid_price_1;...;mid_price;profit_and_loss
2;0;PEBBLES_XL;9994;...;10000.0;0.0
```

Only `day`, `timestamp`, `product`, `mid_price` are used.

---

## Method

1. Load & pivot → wide mid-price matrix (time × product)
2. Log-returns → stationarity
3. Z-score normalise each series
4. For each lag k ∈ [−max_lag, +max_lag]:  
   `corr(leader[t], follower[t+k])` via Pearson + p-value
5. Best positive lag = argmax |corr| for k ≥ 1
6. Significance: p < α
7. N×N: compare corr(A→B) vs corr(B→A) → net_leader, lead_strength, directed graph

---

## Project Structure

```
prosperity-lag-detector/
├── prosperity_lag_analyzer.py   # Main analysis script
├── requirements.txt
├── .gitignore
├── README.md
└── output/                      # Generated plots & CSVs (git-ignored)
```

---

## License

MIT