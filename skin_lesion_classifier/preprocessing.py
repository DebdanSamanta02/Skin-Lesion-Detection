import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

import config


class Processing:
    def filter_data(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path, low_memory=False)
        drop_cols = [
            "isic_id", "image_type", "tbp_lv_location_simple", "copyright_license",
            "lesion_id", "iddx_full", "iddx_1", "iddx_2", "iddx_3", "iddx_4", "iddx_5",
            "mel_mitotic_index", "mel_thick_mm",
        ]
        return df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    def set_datatypes(self, df: pd.DataFrame) -> pd.DataFrame:
        if "age_approx" in df.columns:
            df["age_approx"] = df["age_approx"].replace("NA", -1)

        int_cols = ["target", "age_approx", "tbp_lv_symm_2axis_angle"]
        for col in int_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int16")

        float_cols = [
            "clin_size_long_diam_mm", "tbp_lv_A", "tbp_lv_Aext", "tbp_lv_B", "tbp_lv_Bext",
            "tbp_lv_C", "tbp_lv_Cext", "tbp_lv_H", "tbp_lv_Hext", "tbp_lv_L", "tbp_lv_Lext",
            "tbp_lv_areaMM2", "tbp_lv_area_perim_ratio", "tbp_lv_color_std_mean",
            "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB",
            "tbp_lv_deltaLBnorm", "tbp_lv_eccentricity", "tbp_lv_minorAxisMM",
            "tbp_lv_nevi_confidence", "tbp_lv_norm_border", "tbp_lv_norm_color",
            "tbp_lv_perimeterMM", "tbp_lv_radial_color_std_max", "tbp_lv_stdL", "tbp_lv_stdLExt",
            "tbp_lv_symm_2axis", "tbp_lv_x", "tbp_lv_y", "tbp_lv_z",
        ]
        for col in float_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

        cat_cols = ["sex", "anatom_site_general", "tbp_tile_type", "tbp_lv_location", "attribution"]
        for col in cat_cols:
            if col in df.columns:
                df[col] = df[col].astype("category")

        return df

    def initial_processing(self, path: str) -> pd.DataFrame:
        df = self.filter_data(path)
        return self.set_datatypes(df)


class FeatureEngineering:
    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        df["lesion_size_ratio"]            = df["tbp_lv_minorAxisMM"] / df["clin_size_long_diam_mm"]
        df["lesion_shape_index"]           = df["tbp_lv_areaMM2"] / (df["tbp_lv_perimeterMM"] ** 2)
        df["hue_contrast"]                 = (df["tbp_lv_H"] - df["tbp_lv_Hext"]).abs()
        df["luminance_contrast"]           = (df["tbp_lv_L"] - df["tbp_lv_Lext"]).abs()
        df["lesion_color_difference"]      = np.sqrt(df["tbp_lv_deltaA"]**2 + df["tbp_lv_deltaB"]**2 + df["tbp_lv_deltaL"]**2)
        df["border_complexity"]            = df["tbp_lv_norm_border"] + df["tbp_lv_symm_2axis"]
        df["3d_position_distance"]         = np.sqrt(df["tbp_lv_x"]**2 + df["tbp_lv_y"]**2 + df["tbp_lv_z"]**2)
        df["perimeter_to_area_ratio"]      = df["tbp_lv_perimeterMM"] / df["tbp_lv_areaMM2"]
        df["lesion_visibility_score"]      = df["tbp_lv_deltaLBnorm"] + df["tbp_lv_norm_color"]
        df["symmetry_border_consistency"]  = df["tbp_lv_symm_2axis"] * df["tbp_lv_norm_border"]
        df["color_consistency"]            = df["tbp_lv_stdL"] / df["tbp_lv_Lext"]
        df["size_age_interaction"]         = df["clin_size_long_diam_mm"] * df["age_approx"]
        df["hue_color_std_interaction"]    = df["tbp_lv_H"] * df["tbp_lv_color_std_mean"]
        df["lesion_severity_index"]        = (df["tbp_lv_norm_border"] + df["tbp_lv_norm_color"] + df["tbp_lv_eccentricity"]) / 3
        df["color_contrast_index"]         = df["tbp_lv_deltaA"] + df["tbp_lv_deltaB"] + df["tbp_lv_deltaL"] + df["tbp_lv_deltaLBnorm"]
        df["log_lesion_area"]              = np.log(df["tbp_lv_areaMM2"] + 1)
        df["normalized_lesion_size"]       = df["clin_size_long_diam_mm"] / df["age_approx"]
        df["mean_hue_difference"]          = (df["tbp_lv_H"] + df["tbp_lv_Hext"]) / 2
        df["std_dev_contrast"]             = np.sqrt((df["tbp_lv_deltaA"]**2 + df["tbp_lv_deltaB"]**2 + df["tbp_lv_deltaL"]**2) / 3)
        df["color_shape_composite_index"]  = (df["tbp_lv_color_std_mean"] + df["tbp_lv_area_perim_ratio"] + df["tbp_lv_symm_2axis"]) / 3
        df["overall_color_difference"]     = (df["tbp_lv_deltaA"] + df["tbp_lv_deltaB"] + df["tbp_lv_deltaL"]) / 3
        df["symmetry_perimeter_interaction"]= df["tbp_lv_symm_2axis"] * df["tbp_lv_perimeterMM"]
        df["comprehensive_lesion_index"]   = (df["tbp_lv_area_perim_ratio"] + df["tbp_lv_eccentricity"] + df["tbp_lv_norm_color"] + df["tbp_lv_symm_2axis"]) / 4
        df["color_uniformity"]             = df["tbp_lv_color_std_mean"] / df["tbp_lv_radial_color_std_max"]
        df["color_uniformity"]             = df["color_uniformity"].replace([np.nan, np.inf, -np.inf], 0)
        df["combined_anatomical_site"]     = (df["anatom_site_general"].astype(str) + "_" + df["tbp_lv_location"].astype(str)).astype("category")
        df["shape_complexity_index"]       = df["border_complexity"] + df["lesion_shape_index"]
        df["3d_lesion_orientation"]        = np.arctan2(df["tbp_lv_y"], df["tbp_lv_x"])
        df["color_variance_ratio"]         = df["tbp_lv_color_std_mean"] / df["tbp_lv_stdLExt"]
        df["border_color_interaction"]     = df["tbp_lv_norm_border"] * df["tbp_lv_norm_color"]
        df["size_color_contrast_ratio"]    = df["clin_size_long_diam_mm"] / df["tbp_lv_deltaLBnorm"]
        df["age_normalized_nevi_confidence"]= df["tbp_lv_nevi_confidence"] / df["age_approx"]
        df["color_asymmetry_index"]        = df["tbp_lv_radial_color_std_max"] * df["tbp_lv_symm_2axis"]
        df["3d_volume_approximation"]      = df["tbp_lv_areaMM2"] * np.sqrt(df["tbp_lv_x"]**2 + df["tbp_lv_y"]**2 + df["tbp_lv_z"]**2)
        df["color_range"]                  = (df["tbp_lv_L"] - df["tbp_lv_Lext"]).abs() + (df["tbp_lv_A"] - df["tbp_lv_Aext"]).abs() + (df["tbp_lv_B"] - df["tbp_lv_Bext"]).abs()
        df["shape_color_consistency"]      = df["tbp_lv_eccentricity"] * df["tbp_lv_color_std_mean"]
        df["border_length_ratio"]          = df["tbp_lv_perimeterMM"] / (2 * np.pi * np.sqrt(df["tbp_lv_areaMM2"] / np.pi))
        df["age_size_symmetry_index"]      = df["age_approx"] * df["clin_size_long_diam_mm"] * df["tbp_lv_symm_2axis"]
        return df

    def grouped_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        for ch in ["A", "B", "C", "H", "L"]:
            col = f"tbp_lv_{ch}"
            col_ext = f"tbp_lv_{ch}ext"
            ratio_col = f"tbp_lv_ratio_{ch}"
            contrast_col = f"tbp_lv_contrast_{ch}"

            df[ratio_col] = (
                df[col] / (df[col_ext] * df.groupby("age_approx")[col].transform("min"))
            ).astype("float32")
            df[contrast_col] = (df[col] - df[col_ext]).astype("float32")

            df[f"tbp_lv_patient_{ratio_col.split('_', 2)[-1]}"] = (
                df[ratio_col] / df.groupby("patient_id")[ratio_col].transform("mean")
            ).astype("float32")
            df[f"tbp_lv_patient_{contrast_col.split('_', 2)[-1]}"] = (
                df[contrast_col] / df.groupby("patient_id")[contrast_col].transform("mean")
            ).astype("float32")
            df[f"tbp_lv_age_{ratio_col.split('_', 2)[-1]}"] = (
                df[ratio_col] / df.groupby("age_approx")[ratio_col].transform("mean")
            ).astype("float32")
            df[f"tbp_lv_age_{contrast_col.split('_', 2)[-1]}"] = (
                df[contrast_col] / df.groupby("age_approx")[contrast_col].transform("mean")
            ).astype("float32")

        return df

    def downsample_majority(self, df: pd.DataFrame, neg_ratio: int) -> pd.DataFrame:
        pos = df[df["target"] == 1]
        neg = df[df["target"] == 0].sample(n=int(len(pos) * neg_ratio), random_state=23)
        return pd.concat([neg, pos], ignore_index=True)

    def extract_cat_cols(self, df: pd.DataFrame) -> list:
        return df.select_dtypes(include=["category"]).columns.tolist()

    def process_data(self, df: pd.DataFrame, neg_ratio: int | None = None, is_train: bool = True) -> tuple[pd.DataFrame, list]:
        if config.METADATA_FEATURES:
            df = self.feature_engineering(df)
        if config.GROUPBY_FEATURES:
            df = self.grouped_feature_engineering(df)

        cat_cols = self.extract_cat_cols(df)

        if is_train and neg_ratio is not None:
            df = self.downsample_majority(df, neg_ratio)

        if is_train:
            df = df.dropna(how="any")

        return df, cat_cols


def encode_and_scale(data: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    num_cols = data.select_dtypes(["number"]).columns
    num_cols = [c for c in num_cols if c != "target"]

    scaler = StandardScaler()
    data[num_cols] = scaler.fit_transform(data[num_cols])

    if config.ENCODE_CAT and cat_cols:
        enc = OrdinalEncoder(
            categories="auto", dtype=np.int16,
            handle_unknown="use_encoded_value",
            unknown_value=-2, encoded_missing_value=-1,
        )
        data[cat_cols] = enc.fit_transform(data[cat_cols])

    return data


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    v1 = int(df[df["target"] == 0].shape[0] * 0.6)
    v2 = int(df[df["target"] == 1].shape[0] * 0.4)
    train = pd.concat([df[df["target"] == 0].iloc[:v1], df[df["target"] == 1].iloc[:v2]])
    test  = pd.concat([df[df["target"] == 0].iloc[v1:], df[df["target"] == 1].iloc[v2:]])
    return train.sample(frac=1, random_state=42), test.sample(frac=1, random_state=42)
