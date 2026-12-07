# Step 2a: park-neutral pitch features

Snapshot `2026-12-05` · generated 2026-12-07

Each trait is fit as pitcher x pitch type x season + park x season + month, by level and pitch family, with park effects shrunk toward zero by sample size. Park-neutral traits subtract the park and month effects. Horizontal break is arm-side positive; movement in inches, velocity in mph, spin in rpm, release in feet.

## 1. Largest park effects (fastballs, averaged over seasons)

| level | trait | park SD | lowest | highest |
|---|---|---|---|---|
| aaa | hb_arm | 0.57 | Isotopes Park -1.46, The Ballpark at America First Square -1.42, Greater Nevada Field -1.26 | Sutter Health Park +0.79, Cheney Stadium +0.96 |
| aaa | ivb | 0.60 | Isotopes Park -1.53, The Ballpark at America First Square -1.52, Greater Nevada Field -1.30 | Sutter Health Park +0.78, Cheney Stadium +0.82 |
| aaa | release_extension | 0.03 | Werner Park -0.06, Chickasaw Bricktown Ballpark -0.04, Principal Park -0.03 | Smith's Ballpark +0.04, Isotopes Park +0.04 |
| aaa | release_pos_z | 0.08 | Isotopes Park -0.12, Southwest University Park -0.10, PNC Field -0.08 | NBT Bank Stadium +0.13, Coca-Cola Park +0.22 |
| aaa | release_speed | 0.19 | NBT Bank Stadium -0.40, Werner Park -0.34, Sahlen Field -0.30 | Las Vegas Ballpark +0.23, Southwest University Park +0.36 |
| aaa | release_spin_rate | 12.95 | The Ballpark at America First Square -28.80, Sahlen Field -16.53, Louisville Slugger Field -11.55 | Victory Field +14.38, CHS Field +14.65 |
| mlb | hb_arm | 0.48 | Coors Field -2.10, Truist Park -0.36, Sahlen Field -0.32 | Oakland Coliseum +0.48, Tropicana Field +0.84 |
| mlb | ivb | 0.56 | Coors Field -2.37, Sahlen Field -0.59, Kauffman Stadium -0.33 | Minute Maid Park +0.72, Tropicana Field +1.06 |
| mlb | release_extension | 0.05 | Sahlen Field -0.16, Sutter Health Park -0.08, George M. Steinbrenner Field -0.07 | Oakland Coliseum +0.03, Tropicana Field +0.05 |
| mlb | release_pos_z | 0.06 | Comerica Park -0.09, Fenway Park -0.06, Petco Park -0.06 | Minute Maid Park +0.11, Citizens Bank Park +0.12 |
| mlb | release_speed | 0.14 | Oakland Coliseum -0.19, Comerica Park -0.15, George M. Steinbrenner Field -0.14 | Chase Field +0.20, Sahlen Field +0.46 |
| mlb | release_spin_rate | 13.50 | Angel Stadium -18.32, Oracle Park -18.14, Oakland Coliseum -10.99 | Target Field +14.16, Minute Maid Park +19.40 |

## 2. Year-to-year stability of park effects

Correlation of the same park's effect in consecutive seasons (parks with 2,000+ pitches). High values mean the effect is a real, persistent property of the park (air, altitude, camera setup).

| family | trait | aaa | mlb |
|---|---|---|---|
| breaking | arm_angle | 0.20 | 0.38 |
| breaking | hb_arm | 0.92 | 0.88 |
| breaking | ivb | 0.47 | 0.53 |
| breaking | rel_side_arm | 0.61 | 0.32 |
| breaking | release_extension | 0.50 | 0.50 |
| breaking | release_pos_z | 0.89 | 0.79 |
| breaking | release_speed | 0.60 | 0.49 |
| breaking | release_spin_rate | 0.49 | 0.43 |
| breaking | spin_axis_dev | 0.63 | 0.77 |
| breaking | vaa_adj | 0.82 | 0.75 |
| cutter | arm_angle | -0.23 | 0.26 |
| cutter | hb_arm | 0.73 | 0.19 |
| cutter | ivb | 0.72 | 0.50 |
| cutter | rel_side_arm | 0.83 | 0.51 |
| cutter | release_extension | 0.17 | 0.45 |
| cutter | release_pos_z | 0.88 | 0.57 |
| cutter | release_speed | 0.53 | 0.53 |
| cutter | release_spin_rate | 0.44 | -0.03 |
| cutter | spin_axis_dev | 0.67 | 0.63 |
| cutter | vaa_adj | 0.83 | 0.39 |
| fastball | arm_angle | 0.15 | 0.47 |
| fastball | hb_arm | 0.94 | 0.94 |
| fastball | ivb | 0.95 | 0.95 |
| fastball | rel_side_arm | 0.56 | 0.39 |
| fastball | release_extension | 0.43 | 0.52 |
| fastball | release_pos_z | 0.88 | 0.79 |
| fastball | release_speed | 0.70 | 0.64 |
| fastball | release_spin_rate | 0.46 | 0.49 |
| fastball | spin_axis_dev | 0.71 | 0.55 |
| fastball | vaa_adj | 0.82 | 0.81 |
| offspeed | arm_angle | 0.20 | 0.42 |
| offspeed | hb_arm | 0.95 | 0.95 |
| offspeed | ivb | 0.60 | 0.73 |
| offspeed | rel_side_arm | 0.33 | 0.34 |
| offspeed | release_extension | 0.43 | 0.45 |
| offspeed | release_pos_z | 0.87 | 0.78 |
| offspeed | release_speed | 0.44 | 0.51 |
| offspeed | release_spin_rate | 0.39 | 0.45 |
| offspeed | spin_axis_dev | 0.64 | 0.63 |
| offspeed | vaa_adj | 0.82 | 0.73 |

## 3. Month effects (fastballs)

Cold months carry more movement (denser air) and slightly lower velocity (early-season ramp-up).

| month | aaa hb_arm | aaa ivb | aaa release_speed | mlb hb_arm | mlb ivb | mlb release_speed |
|---|---|---|---|---|---|---|
| +3.00 | +0.07 | +0.43 | -0.12 | +0.08 | +0.37 | -0.10 |
| +4.00 | +0.14 | +0.43 | -0.17 | +0.14 | +0.46 | -0.24 |
| +5.00 | +0.01 | +0.14 | +0.03 | +0.06 | +0.20 | -0.03 |
| +6.00 | -0.11 | -0.18 | +0.12 | -0.11 | -0.14 | +0.10 |
| +7.00 | -0.12 | -0.24 | +0.05 | -0.15 | -0.26 | +0.08 |
| +8.00 | -0.02 | -0.16 | +0.01 | -0.08 | -0.19 | +0.05 |
| +9.00 | +0.12 | -0.07 | -0.03 | +0.11 | -0.05 | +0.03 |
| +10.00 |  |  |  | +0.23 | +0.09 | -0.04 |

Full tables: `data/processed/park_effects.csv`, `data/processed/month_effects.csv`
