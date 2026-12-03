# Dataset Audit Report

## 1. Source Access & Licences

| Source | Stage | Access Status | Licence | Domain | Notes |
|---|---|---|---|---|---|
| `dtu-pcas/AgriField-40K` | stage1 | Public (Hugging Face) | CC-BY-SA-4.0 | unknown (field RGB: handheld/robot/UAV) | Stratified sample (~5,200 of 39,963) across 28 source prefixes |
| `haideraltahan/wds_places365` (Places365) | stage1 | Public (Hugging Face) | Places365-Research (academic/non-commercial) | unknown (ground-level web/camera) | 35 non-agricultural classes (built, natural, water/sky) |
| `timm/resisc45` (NWPU-RESISC45) | stage1 | Public (Hugging Face) | Academic-Research | satellite | 10 non-farm aerial/satellite classes |
| `Mobiusi/Agricultural-Climate-Adaptation-Research-Dataset` | stage2 | **Blocked (HTTP 401 Unauthorized / Not Found)** | Unknown | - | Requires Hugging Face login/access or unavailable; 0 images collected |
| `PlantStress` (ETHZ `doi:10.3929/ethz-c-000788562` / OPIA `dataId=31`) | stage2 | Public (ETHZ Research Collection / OPIA) | ETHZ-Research-Collection | unknown (controlled stationary RGB) | 2-class mapping across 30 boxes: `0_no_stress` = `Water=1 Sufficient` (21 boxes), `1_drought_stress` = `Water=2 Drying` (9 boxes); both classes restricted to later-half dates (`>= 20180223`) so dates are matched across classes. |

## 2. Duplicates & Corrupted Images Removed

| Source | Corrupted / Unreadable | Exact Byte Duplicates | Near-Duplicates (pHash dist=0) | Total Removed |
|---|---|---|---|---|
| AgriField-40K | 0 | 0 | 1 | 1 |
| NWPU-RESISC45 | 0 | 0 | 1 | 1 |
| Places365 | 0 | 0 | 0 | 0 |
| PlantStress | 0 | 0 | 0 | 0 |

## 3. Counts per Class per Split

### Stage 1

| Split | agricultural | non_agricultural | Total |
|---|---|---|---|
| train | 3640 | 3499 | 7139 |
| val | 778 | 750 | 1528 |
| test | 780 | 750 | 1530 |

### Stage 2

| Split | 0_no_stress | 1_drought_stress | Total |
|---|---|---|---|
| train | 120 | 48 | 168 |
| val | 24 | 8 | 32 |
| test | 24 | 16 | 40 |

## 4. Source × Class Table

| Stage | Source | Class | Count |
|---|---|---|---|
| stage1 | AgriField-40K | agricultural | 5198 |
| stage1 | NWPU-RESISC45 | non_agricultural | 1499 |
| stage1 | Places365 | non_agricultural | 3500 |
| stage2 | PlantStress | 0_no_stress | 168 |
| stage2 | PlantStress | 1_drought_stress | 72 |

## 5. Stage 2 Design & Cutoff Note

- `Mobiusi/Agricultural-Climate-Adaptation-Research-Dataset` returned HTTP 401 (requires authentication or unavailable), so Stage 2 uses `PlantStress` as a 2-class task (`0_no_stress` vs `1_drought_stress`) instead of 4-level drought severity.
- **Date cutoff (date-matched across classes)**: Both `0_no_stress` (`Water=1 Sufficient`, 21 boxes) and `1_drought_stress` (`Water=2 Drying`, boxes `13–15, 19–21, 28–30`) use **only the later half of the 16 measurement dates** (`>= 20180223`, days after sowing 36–70: `20180223, 20180226, 20180302, 20180305, 20180308, 20180312, 20180315, 20180329`). Dates are matched across classes to avoid date/plant-size confounding while ensuring drying stress has had time to manifest visually.
- **Box-level group split**: Split strictly by box (30 boxes total, zero box overlap across splits): `0_no_stress` (15 train / 3 val / 3 test boxes), `1_drought_stress` (6 train / 1 val / 2 test boxes). Note that `PlantStress` boxes also vary in nitrogen and weed treatments (`IndicatorData.m`).
