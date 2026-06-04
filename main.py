# =============================================================
# REN-01: Wind Turbine Power Curve Deviation Analysis
# Author: Jodel Heart Calimlim
# Course: Computer Programming 1 | AY 2026
# Dataset: Wind Turbine SCADA Dataset (berkerisen, Kaggle)
# Unique Filter: Wind Speed Regime — runtime-computed
#                Below-Rated (<13 m/s) vs Above-Rated (≥13 m/s)
# Derived Variable: Power Curve Deviation (PCD)
#                   PCD = LV ActivePower - Theoretical Power Curve
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import plotly.graph_objects as go
import os
import warnings
warnings.filterwarnings('ignore')

# ── Directory Setup ──────────────────────────────────────────
os.makedirs('data',    exist_ok=True)
os.makedirs('outputs', exist_ok=True)

# ── Column Name Map ──────────────────────────────────────────
COL_MAP = {
    'date/time'                       : 'Datetime',
    'lv activepower (kw)'             : 'ActivePower',
    'wind speed (m/s)'                : 'WindSpeed',
    'theoretical_power_curve (kwh)'   : 'TheoreticalPower',
    'wind direction (°)'              : 'WindDirection',
    'wind direction (?)'              : 'WindDirection',
}

KEY_COLS = ['PCD', 'ActivePower', 'WindSpeed',
            'TheoreticalPower', 'WindDirection']

# Rated wind speed threshold (m/s) — physics-derived boundary
# Below-Rated: cubic power scaling zone (power ∝ v³)
# Above-Rated: pitch-control zone (power capped at rated)
RATED_WIND_SPEED = 13.0


class WindTurbinePipeline:
    """
    Object-Oriented Python pipeline for automated ingestion,
    cleaning, statistical analysis, and visualization of
    wind turbine SCADA telemetry.
    Analyzes Power Curve Deviation (PCD) behavior across
    Below-Rated and Above-Rated wind speed regimes using
    a runtime-computed wind speed classification filter.
    """

    def __init__(self, filepath: str):
        self.filepath     = filepath
        self.df_raw       = None
        self.df_clean     = None
        self.df_below     = None   # WindSpeed < 13 m/s
        self.df_above     = None   # WindSpeed >= 13 m/s
        self.stats        = {}

    # =========================================================
    # MODULE 1 — DATA INGESTION
    # =========================================================
    def ingest(self) -> pd.DataFrame:
        """
        Ingests the SCADA CSV using pd.read_csv() directly.
        Applies the unique programmatic filter:
        Wind Speed Regime classification derived at runtime
        from the Wind Speed column.
        Below-Rated : WindSpeed < 13 m/s
                      (cubic power-scaling aerodynamic zone)
        Above-Rated : WindSpeed >= 13 m/s
                      (pitch-controlled rated power zone)
        Also derives PCD = ActivePower - TheoreticalPower
        as the primary analytical variable.
        """
        print("[INGESTION] Starting data ingestion...")
        print(f"[INGESTION] Source: {self.filepath}")

        try:
            df = pd.read_csv(self.filepath)
            print(f"[INGESTION] Raw rows loaded   : {len(df):,}")
            print(f"[INGESTION] Raw columns       : "
                  f"{list(df.columns)}")

            # Rename columns (case-insensitive)
            rename_dict = {}
            for raw_col in df.columns:
                key = str(raw_col).lower().strip()
                if key in COL_MAP:
                    rename_dict[raw_col] = COL_MAP[key]
            df.rename(columns=rename_dict, inplace=True)
            df = df.loc[:, ~df.columns.duplicated(keep='first')]
            print(f"[INGESTION] Renamed columns   : "
                  f"{list(df.columns)}")

            # Verify required columns
            for req in ['ActivePower', 'WindSpeed',
                        'TheoreticalPower']:
                if req not in df.columns:
                    raise ValueError(
                        f"{req} not found after rename.\n"
                        f"Available: {list(df.columns)}\n"
                        "Update COL_MAP to match your file."
                    )

            # Parse Datetime
            if 'Datetime' in df.columns:
                df['Datetime'] = pd.to_datetime(
                    df['Datetime'], dayfirst=True, errors='coerce'
                )
                df['Month']  = df['Datetime'].dt.month
                df['Hour']   = df['Datetime'].dt.hour

            # Coerce numerics
            for col in ['ActivePower', 'WindSpeed',
                        'TheoreticalPower', 'WindDirection']:
                if col in df.columns:
                    df[col] = pd.to_numeric(
                        df[col], errors='coerce'
                    )

            # ── Derived Variable: Power Curve Deviation ───────
            # PCD = actual output minus manufacturer's rated
            # output for the measured wind speed.
            # Negative PCD = under-performance (most common).
            # Positive PCD = over-performance (rare).
            df['PCD'] = df['ActivePower'] - df['TheoreticalPower']

            # ── Unique Programmatic Filter ────────────────────
            # Wind Speed Regime split at rated speed 13 m/s.
            # Below-Rated: cubic wind-power scaling zone where
            #   aerodynamic efficiency governs output and
            #   deviations indicate blade fouling or pitch error.
            # Above-Rated: pitch-control zone where output is
            #   capped at rated power and deviations indicate
            #   curtailment, fault, or control anomaly.
            df['Regime'] = np.where(
                df['WindSpeed'] >= RATED_WIND_SPEED,
                'Above-Rated', 'Below-Rated'
            )

            below_n = (df['Regime'] == 'Below-Rated').sum()
            above_n = (df['Regime'] == 'Above-Rated').sum()
            print(f"[INGESTION] Rated speed threshold: "
                  f"{RATED_WIND_SPEED} m/s")
            print(f"[INGESTION] Below-Rated (<13 m/s): "
                  f"{below_n:,} records")
            print(f"[INGESTION] Above-Rated (≥13 m/s): "
                  f"{above_n:,} records")

            self.df_raw = df.reset_index(drop=True)
            self.df_raw.to_csv(
                'data/dataset_original.csv', index=False
            )
            print("[INGESTION] Saved: data/dataset_original.csv")
            print("[INGESTION] Complete.")

        except FileNotFoundError:
            print(f"[INGESTION] ERROR — File not found: "
                  f"{self.filepath}")
            raise

        return self.df_raw

    # =========================================================
    # MODULE 2 — AUTOMATED CLEANING
    # =========================================================
    def clean(self) -> pd.DataFrame:
        """
        Performs automated data cleaning:
        - Removes duplicate records
        - Physical range validation (NaN-safe)
        - Removes residual NaN rows on primary columns
        - Splits into Below-Rated and Above-Rated groups
        """
        print("\n[CLEANING] Starting automated cleaning...")

        if self.df_raw is None:
            raise RuntimeError("No raw data. Run ingest() first.")

        df = self.df_raw.copy()
        initial_rows = len(df)

        try:
            # Step 1 — Remove duplicates
            dupes = df.duplicated().sum()
            df.drop_duplicates(inplace=True)
            print(f"[CLEANING] Duplicates removed  : {dupes:,}")

            # Step 2 — Physical range validation (NaN-safe)
            range_bounds = {
                'ActivePower'     : (-500, 5000),
                'WindSpeed'       : (0, 50),
                'TheoreticalPower': (-500, 5000),
                'WindDirection'   : (0, 360),
            }
            for col, (lo, hi) in range_bounds.items():
                if col in df.columns:
                    out_of_range = (
                        df[col].notna() &
                        ~df[col].between(lo, hi)
                    )
                    df = df[~out_of_range]

            # Step 3 — Drop NaN on primary columns
            before_drop = len(df)
            df.dropna(
                subset=['ActivePower', 'WindSpeed',
                        'TheoreticalPower'],
                inplace=True
            )
            print(f"[CLEANING] NaN rows removed    : "
                  f"{before_drop - len(df):,}")

            # Step 4 — Recompute PCD and Regime on clean data
            df['PCD'] = df['ActivePower'] - df['TheoreticalPower']
            df['Regime'] = np.where(
                df['WindSpeed'] >= RATED_WIND_SPEED,
                'Above-Rated', 'Below-Rated'
            )

            self.df_below = (
                df[df['Regime'] == 'Below-Rated'].copy()
            )
            self.df_above = (
                df[df['Regime'] == 'Above-Rated'].copy()
            )
            self.df_clean = df.reset_index(drop=True)

            self.df_clean.to_csv(
                'data/dataset_cleaned.csv', index=False
            )

            print(f"[CLEANING] Initial rows        : "
                  f"{initial_rows:,}")
            print(f"[CLEANING] Final clean rows    : {len(df):,}")
            print(f"[CLEANING] Below-Rated rows    : "
                  f"{len(self.df_below):,}")
            print(f"[CLEANING] Above-Rated rows    : "
                  f"{len(self.df_above):,}")
            print(f"[CLEANING] PCD range           : "
                  f"{df['PCD'].min():.2f} to "
                  f"{df['PCD'].max():.2f} kW")
            print("[CLEANING] Saved: data/dataset_cleaned.csv")

        except Exception as e:
            print(f"[CLEANING] ERROR — {e}")
            raise

        return self.df_clean

    # =========================================================
    # MODULE 2B — DATASET PROFILE
    # =========================================================
    def dataset_profile(self):
        """
        Generates a 3x3 dataset characterization figure.
        Saved to outputs/plot0_dataset_profile.png.
        """
        print("\n[PROFILE] Generating dataset profile...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            fig, axes = plt.subplots(3, 3, figsize=(16, 12))
            fig.suptitle(
                'Dataset Characterization — Wind Turbine SCADA\n'
                'Power Curve Deviation Analysis'
                ' | 10-Minute Intervals | 2018',
                fontsize=14, fontweight='bold'
            )

            bl_n = len(self.df_below)
            ab_n = len(self.df_above)

            # Panel 1: Regime distribution bar
            axes[0,0].bar(
                ['Below-Rated\n(<13 m/s)',
                 'Above-Rated\n(≥13 m/s)'],
                [bl_n, ab_n],
                color=['#457B9D', '#E63946'],
                edgecolor='white'
            )
            axes[0,0].set_title('Wind Speed Regime Distribution',
                                 fontweight='bold')
            axes[0,0].set_ylabel('Record Count')
            for i, v in enumerate([bl_n, ab_n]):
                axes[0,0].text(i, v + 50, f'{v:,}',
                                ha='center', fontsize=9)

            # Panel 2: PCD histogram
            axes[0,1].hist(
                self.df_clean['PCD'].dropna(), bins=60,
                color='#E9C46A', alpha=0.8, edgecolor='white'
            )
            axes[0,1].axvline(0, color='black',
                               linestyle='--', linewidth=1,
                               label='Zero deviation')
            axes[0,1].set_title('Power Curve Deviation (kW)',
                                 fontweight='bold')
            axes[0,1].legend(fontsize=8)

            # Panel 3: Wind Speed histogram
            axes[0,2].hist(
                self.df_clean['WindSpeed'].dropna(), bins=50,
                color='#2A9D8F', alpha=0.8, edgecolor='white'
            )
            axes[0,2].axvline(RATED_WIND_SPEED, color='red',
                               linestyle='--', linewidth=1.5,
                               label=f'Rated ({RATED_WIND_SPEED}m/s)')
            axes[0,2].set_title('Wind Speed (m/s)',
                                 fontweight='bold')
            axes[0,2].legend(fontsize=8)

            # Panel 4: ActivePower histogram
            axes[1,0].hist(
                self.df_clean['ActivePower'].dropna(), bins=50,
                color='#E63946', alpha=0.8, edgecolor='white'
            )
            axes[1,0].set_title('Active Power (kW)',
                                  fontweight='bold')

            # Panel 5: TheoreticalPower histogram
            axes[1,1].hist(
                self.df_clean['TheoreticalPower'].dropna(),
                bins=50, color='#457B9D', alpha=0.8,
                edgecolor='white'
            )
            axes[1,1].set_title('Theoretical Power (kW)',
                                  fontweight='bold')

            # Panel 6: Wind Direction histogram
            if 'WindDirection' in self.df_clean.columns:
                axes[1,2].hist(
                    self.df_clean['WindDirection'].dropna(),
                    bins=36, color='#6D6875', alpha=0.8,
                    edgecolor='white'
                )
                axes[1,2].set_title('Wind Direction (°)',
                                     fontweight='bold')

            # Panel 7: Class balance pie
            axes[2,0].pie(
                [bl_n, ab_n],
                labels=['Below-Rated', 'Above-Rated'],
                colors=['#457B9D', '#E63946'],
                autopct='%1.1f%%', startangle=90
            )
            axes[2,0].set_title('Regime Balance (%)',
                                  fontweight='bold')

            # Panel 8: PCD boxplot by regime
            bp = axes[2,1].boxplot(
                [self.df_below['PCD'].dropna().to_numpy(),
                 self.df_above['PCD'].dropna().to_numpy()],
                labels=['Below-Rated', 'Above-Rated'],
                patch_artist=True
            )
            bp['boxes'][0].set_facecolor('#457B9D')
            bp['boxes'][1].set_facecolor('#E63946')
            axes[2,1].axhline(0, color='black',
                               linestyle='--', linewidth=1)
            axes[2,1].set_title('PCD Spread by Regime',
                                  fontweight='bold')
            axes[2,1].set_ylabel('PCD (kW)')

            # Panel 9: Power curve overview scatter
            sample = self.df_clean.sample(
                min(3000, len(self.df_clean)), random_state=42
            )
            axes[2,2].scatter(
                sample['WindSpeed'],
                sample['ActivePower'],
                c=sample['WindSpeed'],
                cmap='coolwarm', alpha=0.3, s=8
            )
            ws_range = np.linspace(
                0, self.df_clean['WindSpeed'].max(), 200
            )
            tc_mean = (
                self.df_clean
                .groupby(
                    self.df_clean['WindSpeed'].round(0)
                )['TheoreticalPower'].mean()
            )
            axes[2,2].plot(
                tc_mean.index, tc_mean.values,
                color='black', linewidth=1.5,
                label='Theoretical curve'
            )
            axes[2,2].axvline(
                RATED_WIND_SPEED, color='red',
                linestyle='--', linewidth=1,
                label=f'Rated speed'
            )
            axes[2,2].set_title('Power Curve Overview',
                                  fontweight='bold')
            axes[2,2].set_xlabel('Wind Speed (m/s)')
            axes[2,2].set_ylabel('Active Power (kW)')
            axes[2,2].legend(fontsize=7)

            plt.tight_layout()
            plt.savefig('outputs/plot0_dataset_profile.png',
                         dpi=150)
            plt.close()
            print("[PROFILE] Saved: plot0_dataset_profile.png")

        except Exception as e:
            print(f"[PROFILE] ERROR — {e}")
            raise

    # =========================================================
    # MODULE 3 — STATISTICAL ANALYTICS
    # =========================================================
    def analyze(self) -> dict:
        """
        Computes full engineering-grade analytics:
        - Descriptive Statistics + Kurtosis (NumPy)
        - Pearson Correlation Matrix (full dataset)
        - Dual Outlier Detection: IQR + Z-score
        - SPC Limits on PCD (UCL/LCL)
        - 24-hr Rolling Mean of PCD
        """
        print("\n[ANALYSIS] Starting statistical analytics...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            key_cols = [
                c for c in KEY_COLS
                if c in self.df_clean.columns
            ]

            # ── Descriptive Statistics + Kurtosis ────────────
            for group_name, group_df in [
                ('Below-Rated', self.df_below),
                ('Above-Rated', self.df_above)
            ]:
                group_stats = {}
                for col in key_cols:
                    arr = group_df[col].dropna().to_numpy()
                    if len(arr) == 0:
                        continue
                    s = pd.Series(arr)
                    group_stats[col] = {
                        'mean'    : float(np.mean(arr)),
                        'median'  : float(np.median(arr)),
                        'std'     : float(np.std(arr)),
                        'var'     : float(np.var(arr)),
                        'min'     : float(np.min(arr)),
                        'max'     : float(np.max(arr)),
                        'skew'    : float(s.skew()),
                        'kurtosis': float(s.kurtosis()),
                        'n'       : int(len(arr))
                    }
                self.stats[group_name] = group_stats

            print("\n[ANALYSIS] PCD — Descriptive Stats:")
            for group in ['Below-Rated', 'Above-Rated']:
                t = self.stats[group].get('PCD', {})
                print(f"\n  [{group}]")
                print(f"  N        : {t.get('n',0):,}")
                print(f"  Mean PCD : {t.get('mean',0):.4f} kW")
                print(f"  Median   : {t.get('median',0):.4f} kW")
                print(f"  Std      : {t.get('std',0):.4f}")
                print(f"  Var      : {t.get('var',0):.4f}")
                print(f"  Skew     : {t.get('skew',0):.4f}")
                print(f"  Kurtosis : {t.get('kurtosis',0):.4f}")

            # ── Pearson Correlation ───────────────────────────
            corr_matrix = {}
            for col in key_cols:
                corr_matrix[col] = {}
                for col2 in key_cols:
                    try:
                        a1 = self.df_clean[col].dropna().to_numpy()
                        a2 = self.df_clean[col2].dropna().to_numpy()
                        n  = min(len(a1), len(a2))
                        r  = float(
                            np.corrcoef(a1[:n], a2[:n])[0, 1]
                        )
                        corr_matrix[col][col2] = round(r, 4)
                    except Exception:
                        corr_matrix[col][col2] = None

            self.stats['correlation'] = corr_matrix

            print("\n[ANALYSIS] Pearson Correlations with PCD:")
            for col in key_cols:
                if col != 'PCD':
                    r = corr_matrix.get('PCD', {}).get(col)
                    if r is not None:
                        print(f"  r(PCD, {col:<20}): {r:+.4f}")

            # ── Dual Outlier Detection ────────────────────────
            iqr_counts    = {}
            zscore_counts = {}

            for col in key_cols:
                arr = self.df_clean[col].dropna().to_numpy()
                if len(arr) == 0:
                    continue
                q1  = np.percentile(arr, 25)
                q3  = np.percentile(arr, 75)
                iqr = q3 - q1
                iqr_counts[col] = int(np.sum(
                    (arr < q1 - 1.5*iqr) |
                    (arr > q3 + 1.5*iqr)
                ))
                std = np.std(arr)
                if std > 0:
                    zscore_counts[col] = int(np.sum(
                        np.abs((arr - np.mean(arr)) / std) > 3
                    ))
                else:
                    zscore_counts[col] = 0

            self.stats['outliers_iqr']    = iqr_counts
            self.stats['outliers_zscore'] = zscore_counts

            print("\n[ANALYSIS] Dual Outlier Detection:")
            print(f"  {'Column':<22} {'IQR':>6} {'IQR%':>7}"
                  f" {'Z-score':>8} {'Z%':>7}")
            print("  " + "-" * 54)
            n_total = len(self.df_clean)
            for col in key_cols:
                ic = iqr_counts.get(col, 0)
                zc = zscore_counts.get(col, 0)
                ip = ic / n_total * 100
                zp = zc / n_total * 100
                print(f"  {col:<22} {ic:>6,} {ip:>6.2f}%"
                      f" {zc:>8,} {zp:>6.2f}%")

            # ── SPC Limits on PCD ─────────────────────────────
            arr_pcd = self.df_clean['PCD'].dropna().to_numpy()
            mu      = float(np.mean(arr_pcd))
            sigma   = float(np.std(arr_pcd))
            ucl     = mu + 3 * sigma
            lcl     = mu - 3 * sigma
            n_above = int(np.sum(arr_pcd > ucl))
            n_below = int(np.sum(arr_pcd < lcl))
            pct_ooc = (n_above + n_below) / len(arr_pcd) * 100

            self.stats['spc'] = {
                'mean': mu, 'std': sigma,
                'UCL': ucl, 'LCL': lcl,
                'n_above_ucl': n_above,
                'n_below_lcl': n_below,
                'pct_out_of_control': pct_ooc
            }

            print("\n[ANALYSIS] SPC Limits — PCD:")
            print(f"  Mean (μ)         : {mu:.4f} kW")
            print(f"  Std  (σ)         : {sigma:.4f}")
            print(f"  UCL  (μ + 3σ)    : {ucl:.4f} kW")
            print(f"  LCL  (μ − 3σ)    : {lcl:.4f} kW")
            print(f"  Points above UCL : {n_above:,}")
            print(f"  Points below LCL : {n_below:,}")
            print(f"  Out-of-control % : {pct_ooc:.2f}%")

            # ── Rolling 24-hr Mean of PCD ─────────────────────
            if 'Datetime' in self.df_clean.columns:
                df_ts = (
                    self.df_clean[['Datetime', 'PCD']]
                    .dropna()
                    .set_index('Datetime')
                    .sort_index()
                )
                df_10min   = df_ts.resample('10min').mean()
                roll_mean  = (
                    df_10min['PCD'].rolling(144).mean()
                )  # 144 × 10min = 24hr

                self.stats['rolling'] = {
                    'mean_overall': float(
                        roll_mean.dropna().mean()
                    ),
                    'mean_max'    : float(
                        roll_mean.dropna().max()
                    ),
                    'mean_min'    : float(
                        roll_mean.dropna().min()
                    ),
                    'std_overall' : float(
                        roll_mean.dropna().std()
                    ),
                }

                print("\n[ANALYSIS] Rolling Statistics "
                      "(24-hr window):")
                for k, v in self.stats['rolling'].items():
                    print(f"  {k:<18}: {v:.4f} kW")

            print("\n[ANALYSIS] Complete.")

        except Exception as e:
            print(f"[ANALYSIS] ERROR — {e}")
            raise

        return self.stats

    # =========================================================
    # MODULE 4 — STATIC VISUALIZATIONS
    # =========================================================
    def visualize(self):
        """
        Generates 4 static publication-quality plots:
        1. Histogram — PCD distribution by regime
        2. Scatter   — Wind Speed vs Active Power with
                       Theoretical Power Curve overlay
                       (the definitive power curve plot)
        3. Heatmap   — Pearson correlation matrix
        4. Violin    — PCD distribution by regime
        """
        print("\n[VISUALIZATION] Generating static plots...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            # ── Plot 1: PCD Histogram ─────────────────────────
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.hist(
                self.df_below['PCD'].dropna(), bins=60,
                alpha=0.7, color='#457B9D',
                label='Below-Rated (<13 m/s)',
                edgecolor='white'
            )
            ax.hist(
                self.df_above['PCD'].dropna(), bins=60,
                alpha=0.7, color='#E63946',
                label='Above-Rated (≥13 m/s)',
                edgecolor='white'
            )
            ax.axvline(0, color='black', linestyle='--',
                        linewidth=1.5, label='Zero deviation')
            if 'spc' in self.stats:
                ax.axvline(
                    self.stats['spc']['UCL'],
                    color='darkred', linestyle=':',
                    linewidth=1.2,
                    label=f"UCL ({self.stats['spc']['UCL']:.1f})"
                )
                ax.axvline(
                    self.stats['spc']['LCL'],
                    color='darkblue', linestyle=':',
                    linewidth=1.2,
                    label=f"LCL ({self.stats['spc']['LCL']:.1f})"
                )
            ax.set_title(
                'Distribution of Power Curve Deviation'
                ' by Wind Speed Regime\n'
                'Wind Turbine SCADA 2018',
                fontsize=13, fontweight='bold'
            )
            ax.set_xlabel('Power Curve Deviation — PCD (kW)')
            ax.set_ylabel('Frequency')
            ax.legend(fontsize=9)
            plt.tight_layout()
            plt.savefig('outputs/plot1_pcd_histogram.png',
                         dpi=150)
            plt.close()
            print("[VISUALIZATION] Saved: plot1_pcd_histogram.png")

            # ── Plot 2: Power Curve Scatter with Overlay ──────
            sample = self.df_clean.sample(
                min(8000, len(self.df_clean)), random_state=42
            )
            fig, ax = plt.subplots(figsize=(11, 7))

            # Below-Rated points
            bl_s = sample[sample['Regime'] == 'Below-Rated']
            ab_s = sample[sample['Regime'] == 'Above-Rated']
            ax.scatter(
                bl_s['WindSpeed'], bl_s['ActivePower'],
                color='#457B9D', alpha=0.35, s=8,
                label='Below-Rated actual'
            )
            ax.scatter(
                ab_s['WindSpeed'], ab_s['ActivePower'],
                color='#E63946', alpha=0.35, s=8,
                label='Above-Rated actual'
            )

            # Theoretical power curve overlay
            tc = (
                self.df_clean
                .groupby(self.df_clean['WindSpeed'].round(1))
                ['TheoreticalPower'].mean()
                .sort_index()
            )
            ax.plot(
                tc.index, tc.values,
                color='black', linewidth=2.5,
                label='Theoretical power curve',
                zorder=5
            )
            ax.axvline(
                RATED_WIND_SPEED, color='grey',
                linestyle='--', linewidth=1.5,
                label=f'Rated speed ({RATED_WIND_SPEED} m/s)',
                zorder=4
            )
            ax.set_title(
                'Wind Speed vs Active Power with'
                ' Theoretical Power Curve Overlay\n'
                'Wind Turbine SCADA 2018 | '
                'Blue = Below-Rated, Red = Above-Rated',
                fontsize=12, fontweight='bold'
            )
            ax.set_xlabel('Wind Speed (m/s)')
            ax.set_ylabel('Active Power (kW)')
            ax.legend(fontsize=9)
            plt.tight_layout()
            plt.savefig('outputs/plot2_power_curve_scatter.png',
                         dpi=150)
            plt.close()
            print("[VISUALIZATION] Saved: "
                  "plot2_power_curve_scatter.png")

            # ── Plot 3: Pearson Correlation Heatmap ───────────
            if 'correlation' in self.stats:
                corr_df = pd.DataFrame(self.stats['correlation'])
                fig, ax = plt.subplots(figsize=(9, 7))
                im = ax.imshow(
                    corr_df.values, cmap='coolwarm',
                    vmin=-1, vmax=1
                )
                plt.colorbar(im, ax=ax, label='Pearson r')
                ax.set_xticks(range(len(corr_df.columns)))
                ax.set_yticks(range(len(corr_df.index)))
                ax.set_xticklabels(
                    corr_df.columns, rotation=45,
                    ha='right', fontsize=9
                )
                ax.set_yticklabels(corr_df.index, fontsize=9)
                for i in range(len(corr_df)):
                    for j in range(len(corr_df.columns)):
                        ax.text(
                            j, i,
                            f"{corr_df.values[i,j]:.2f}",
                            ha='center', va='center',
                            fontsize=8, color='black'
                        )
                ax.set_title(
                    'Pearson Correlation Matrix\n'
                    'Wind Turbine SCADA 2018',
                    fontsize=12, fontweight='bold'
                )
                plt.tight_layout()
                plt.savefig(
                    'outputs/plot3_correlation_heatmap.png',
                    dpi=150
                )
                plt.close()
                print("[VISUALIZATION] Saved: "
                      "plot3_correlation_heatmap.png")

            # ── Plot 4: Violin — PCD by Regime ────────────────
            bl_pcd = self.df_below['PCD'].dropna().to_numpy()
            ab_pcd = self.df_above['PCD'].dropna().to_numpy()

            fig, ax = plt.subplots(figsize=(10, 6))
            if len(bl_pcd) >= 2 and len(ab_pcd) >= 2:
                parts = ax.violinplot(
                    [bl_pcd, ab_pcd],
                    positions=[1, 2],
                    showmedians=True, showextrema=True
                )
                parts['bodies'][0].set_facecolor('#457B9D')
                parts['bodies'][0].set_alpha(0.7)
                parts['bodies'][1].set_facecolor('#E63946')
                parts['bodies'][1].set_alpha(0.7)
                for part in ['cmedians', 'cmins',
                              'cmaxes', 'cbars']:
                    parts[part].set_color('black')
                    parts[part].set_linewidth(1)
            else:
                ax.boxplot([bl_pcd, ab_pcd],
                            labels=['Below-Rated', 'Above-Rated'])

            ax.axhline(0, color='black', linestyle='--',
                        linewidth=1.2, label='Zero deviation')
            if 'spc' in self.stats:
                ax.axhline(
                    self.stats['spc']['UCL'],
                    color='darkred', linestyle=':',
                    linewidth=1.2, label='UCL'
                )
                ax.axhline(
                    self.stats['spc']['LCL'],
                    color='darkblue', linestyle=':',
                    linewidth=1.2, label='LCL'
                )
            ax.set_xticks([1, 2])
            ax.set_xticklabels(
                ['Below-Rated\n(<13 m/s)',
                 'Above-Rated\n(≥13 m/s)']
            )
            ax.set_title(
                'Power Curve Deviation Distribution'
                ' by Wind Speed Regime\n'
                'Wind Turbine SCADA 2018 | SPC Limits Overlaid',
                fontsize=12, fontweight='bold'
            )
            ax.set_ylabel('PCD (kW)')
            ax.legend(fontsize=9)
            plt.tight_layout()
            plt.savefig('outputs/plot4_violin_pcd.png', dpi=150)
            plt.close()
            print("[VISUALIZATION] Saved: plot4_violin_pcd.png")

        except Exception as e:
            print(f"[VISUALIZATION] ERROR — {e}")
            raise

        print("[VISUALIZATION] All static plots complete.")

    # =========================================================
    # MODULE 5 — ANIMATED VISUALIZATIONS
    # =========================================================
    def animate(self):
        """
        Generates 2 animated visualizations:
        1. Plotly — Monthly power curve scatter: actual vs
           theoretical curve building month by month.
           Reveals how the power curve shape and deviation
           evolve across the 2018 monitoring year.
        2. Matplotlib — Rolling 24-hr PCD mean with SPC
           limits, revealing temporal performance drift
           and out-of-control events over the full year.
        """
        print("\n[ANIMATION] Generating animated visualizations...")

        if self.df_clean is None:
            raise RuntimeError("No clean data. Run clean() first.")

        try:
            # ── Animation 1: Plotly Monthly Power Curve ───────
            months = sorted(
                self.df_clean['Month'].dropna().unique()
            )
            month_names = {
                1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr',
                5:'May', 6:'Jun', 7:'Jul', 8:'Aug',
                9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'
            }

            # Theoretical curve (same across months)
            tc_all = (
                self.df_clean
                .groupby(self.df_clean['WindSpeed'].round(1))
                ['TheoreticalPower'].mean()
                .sort_index()
            )

            frames = []
            for m in months:
                df_m = self.df_clean[
                    self.df_clean['Month'] == m
                ].sample(
                    min(1500, len(
                        self.df_clean[
                            self.df_clean['Month'] == m
                        ]
                    )),
                    random_state=42
                )
                frames.append(go.Frame(
                    data=[
                        go.Scatter(
                            x=df_m['WindSpeed'].tolist(),
                            y=df_m['ActivePower'].tolist(),
                            mode='markers',
                            marker=dict(
                                color=df_m['PCD'].tolist(),
                                colorscale='RdYlGn',
                                cmin=-500, cmax=200,
                                size=4, opacity=0.5,
                                colorbar=dict(
                                    title='PCD (kW)'
                                )
                            ),
                            name='Actual'
                        ),
                        go.Scatter(
                            x=tc_all.index.tolist(),
                            y=tc_all.values.tolist(),
                            mode='lines',
                            line=dict(color='black', width=2),
                            name='Theoretical'
                        )
                    ],
                    layout=go.Layout(
                        title_text=(
                            f'Monthly Power Curve — '
                            f'{month_names.get(m, str(m))} 2018'
                            f' | Colored by PCD'
                        )
                    ),
                    name=str(m)
                ))

            m0 = months[0]
            df_m0 = self.df_clean[
                self.df_clean['Month'] == m0
            ].sample(min(1500, sum(
                self.df_clean['Month'] == m0
            )), random_state=42)

            fig = go.Figure(
                data=[
                    go.Scatter(
                        x=df_m0['WindSpeed'].tolist(),
                        y=df_m0['ActivePower'].tolist(),
                        mode='markers',
                        marker=dict(
                            color=df_m0['PCD'].tolist(),
                            colorscale='RdYlGn',
                            cmin=-500, cmax=200,
                            size=4, opacity=0.5,
                            colorbar=dict(title='PCD (kW)')
                        ),
                        name='Actual'
                    ),
                    go.Scatter(
                        x=tc_all.index.tolist(),
                        y=tc_all.values.tolist(),
                        mode='lines',
                        line=dict(color='black', width=2),
                        name='Theoretical'
                    )
                ],
                frames=frames,
                layout=go.Layout(
                    title='Monthly Power Curve vs Theoretical'
                          ' — Wind Turbine SCADA 2018<br>'
                          '<sup>Points colored by PCD:'
                          ' green = over-performance,'
                          ' red = under-performance</sup>',
                    xaxis=dict(
                        title='Wind Speed (m/s)',
                        range=[0,
                               self.df_clean['WindSpeed']
                               .max() * 1.05]
                    ),
                    yaxis=dict(
                        title='Active Power (kW)',
                        range=[
                            self.df_clean['ActivePower'].min()
                            - 50,
                            self.df_clean['ActivePower'].max()
                            * 1.05
                        ]
                    ),
                    shapes=[dict(
                        type='line',
                        x0=RATED_WIND_SPEED,
                        x1=RATED_WIND_SPEED,
                        y0=0, y1=1,
                        xref='x', yref='paper',
                        line=dict(color='grey', dash='dash',
                                  width=1.5)
                    )],
                    updatemenus=[dict(
                        type='buttons', showactive=False,
                        buttons=[
                            dict(
                                label='Play',
                                method='animate',
                                args=[None, dict(
                                    frame=dict(
                                        duration=1000,
                                        redraw=True
                                    ),
                                    fromcurrent=True
                                )]
                            ),
                            dict(
                                label='Pause',
                                method='animate',
                                args=[[None], dict(
                                    frame=dict(
                                        duration=0,
                                        redraw=False
                                    ),
                                    mode='immediate'
                                )]
                            )
                        ]
                    )],
                    sliders=[dict(
                        steps=[dict(
                            args=[[str(m)], dict(
                                frame=dict(
                                    duration=1000, redraw=True
                                ),
                                mode='immediate'
                            )],
                            label=month_names.get(m, str(m)),
                            method='animate'
                        ) for m in months],
                        currentvalue=dict(
                            prefix='Month: ', visible=True
                        )
                    )]
                )
            )
            fig.write_html('outputs/anim1_power_curve.html')
            print("[ANIMATION] Saved: anim1_power_curve.html")

            # ── Animation 2: Rolling PCD with SPC ────────────
            if 'Datetime' not in self.df_clean.columns:
                print("[ANIMATION] Skipping anim2 — "
                      "no Datetime column.")
            else:
                df_ts = (
                    self.df_clean[['Datetime', 'PCD']]
                    .dropna()
                    .set_index('Datetime')
                    .sort_index()
                )
                df_10min  = df_ts.resample('10min').mean()
                roll_mean = (
                    df_10min['PCD'].rolling(144).mean()
                    .dropna()
                )
                roll_dates = roll_mean.index
                roll_vals  = roll_mean.values

                ucl = self.stats['spc']['UCL']
                lcl = self.stats['spc']['LCL']
                mu  = self.stats['spc']['mean']

                n_frames = min(120, len(roll_vals))
                step     = max(1, len(roll_vals) // n_frames)
                frame_idx = list(range(0, len(roll_vals), step))

                fig2, ax2 = plt.subplots(figsize=(12, 5))

                def update_roll(fi):
                    ax2.clear()
                    idx = frame_idx[fi]
                    x = roll_dates[:idx+1]
                    y = roll_vals[:idx+1]

                    ax2.plot(x, y, color='#457B9D',
                              linewidth=1.5,
                              label='24-hr rolling mean PCD')
                    ax2.axhline(ucl, color='darkred',
                                 linestyle='--', linewidth=1.2,
                                 label=f'UCL ({ucl:.1f} kW)')
                    ax2.axhline(lcl, color='darkblue',
                                 linestyle='--', linewidth=1.2,
                                 label=f'LCL ({lcl:.1f} kW)')
                    ax2.axhline(mu, color='grey',
                                 linestyle=':', linewidth=1,
                                 label=f'Mean ({mu:.1f} kW)')
                    ax2.axhline(0, color='black',
                                 linestyle='-', linewidth=0.8,
                                 alpha=0.5)

                    # Highlight OOC points
                    ooc = (y > ucl) | (y < lcl)
                    if ooc.any():
                        ax2.scatter(
                            x[ooc], y[ooc],
                            color='red', s=20, zorder=5,
                            label='Out-of-control'
                        )

                    ax2.set_xlim(
                        roll_dates[0], roll_dates[-1]
                    )
                    ax2.set_ylim(lcl * 1.15, ucl * 1.15)
                    ax2.set_xlabel('Date', fontsize=10)
                    ax2.set_ylabel('PCD (kW)', fontsize=10)
                    ax2.set_title(
                        'Rolling 24-hr Mean PCD with SPC Limits'
                        ' — Wind Turbine SCADA 2018',
                        fontsize=11, fontweight='bold'
                    )
                    ax2.legend(fontsize=8, loc='upper right')
                    ax2.grid(alpha=0.3)
                    plt.tight_layout()

                ani2 = animation.FuncAnimation(
                    fig2, update_roll,
                    frames=len(frame_idx),
                    interval=80, repeat=False
                )
                ani2.save(
                    'outputs/anim2_rolling_pcd_spc.gif',
                    writer='pillow', fps=12
                )
                plt.close()
                print("[ANIMATION] Saved: "
                      "anim2_rolling_pcd_spc.gif")

        except Exception as e:
            print(f"[ANIMATION] ERROR — {e}")
            raise

        print("[ANIMATION] All animations complete.")


# =============================================================
# PIPELINE EXECUTION
# =============================================================
if __name__ == '__main__':

    FILEPATH = (
        r"C:\Users\Heart\Downloads\REN-01\REN-01\wind-turbine-scada\T1.csv"
    )

    pipeline = WindTurbinePipeline(FILEPATH)

    pipeline.ingest()
    pipeline.clean()
    pipeline.dataset_profile()
    pipeline.analyze()
    pipeline.visualize()
    pipeline.animate()

    print("\n[PIPELINE] All modules complete.")
    print("[PIPELINE] Outputs saved to outputs/ directory.")
    print("[PIPELINE] Data saved to data/ directory.")