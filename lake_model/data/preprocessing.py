"""Read daily NLDAS forcing and extract each site's lookback window."""

import re

import numpy as np
import pandas as pd


# Daily NLDAS model inputs, in input order
MET_FEATURES = ['ShortWave', 'LongWave', 'AirTemp', 'RelHum', 'WindSpeed', 'Rain', 'Snow']


class NLDASProcessor:
    """Map sites to NLDAS files and extract complete daily weather windows."""

    def __init__(self, config, metadata_df):
        self.config = config.fixed
        self.metadata_df = metadata_df
        self.nldas_base = self.config.nldas_path
        self.lookback_days = self.config.lookback_days
        self.nldas_cache = {}
        self.site_to_coord = {}

    def build_site_mapping(self):
        """Map each site to its NLDAS grid cell and folder, both parsed from the metadata file paths."""
        metadata = self.metadata_df.copy()
        metadata['site_id'] = metadata['site_id'].astype(str)
        for row in metadata.to_dict('records'):
            source = str(row.get('driver_nldas_filepath', ''))
            match = re.search(r'x\[(\d+)\]_y\[(\d+)\]', source)
            if match is None:
                continue
            hints = set(re.findall(r'NLDAS_([12])(?:\D|$)',
                                   source + ' ' + str(row.get('driver_nldas_zipfile', ''))))
            if len(hints) > 1:
                raise ValueError(f"Conflicting NLDAS folders for {row['site_id']}")
            folder = f"meteorological_inputs_NLDAS_{next(iter(hints), '1')}"
            mapping = {'coord_key': f'{match[1]}_{match[2]}', 'folder': folder}
            previous = self.site_to_coord.get(row['site_id'])
            if previous is not None and previous != mapping:
                raise ValueError(f"Conflicting NLDAS mappings for {row['site_id']}")
            self.site_to_coord[row['site_id']] = mapping
        print(f'Mapped {len(self.site_to_coord)} sites to NLDAS files')
        missing = metadata['site_id'].nunique() - len(self.site_to_coord)
        if missing:
            print(f'Warning: {missing} sites have no NLDAS mapping')

    def load_nldas_file(self, coord_key, folder):
        """Return one grid cell's daily forcing table, or None if its file is missing.

        The file is looked for in the folder, then directly in nldas_path. Results are cached by folder
        and cell.
        """
        key = (folder, coord_key)
        if key in self.nldas_cache:
            return self.nldas_cache[key]
        x, y = coord_key.split('_')
        filename = f'NLDAS_x[{x}]_y[{y}].csv'
        path = self.nldas_base / folder / filename
        if not path.exists():
            path = self.nldas_base / filename
        if not path.exists():
            print(f'Warning: Missing NLDAS file: {self.nldas_base / folder / filename}')
            self.nldas_cache[key] = None
            return None

        data = pd.read_csv(path)
        time_column = 'time' if 'time' in data.columns else 'date'
        if time_column not in data:
            raise ValueError(f'{path}: expected a time or date column')
        dates = pd.DatetimeIndex(pd.to_datetime(data[time_column], errors='raise'))
        if dates.hasnans or dates.has_duplicates or not dates.equals(dates.normalize()):
            raise ValueError(f'{path}: NLDAS dates must be unique daily timestamps')
        missing = set(MET_FEATURES).difference(data.columns)
        if missing:
            raise ValueError(f'{path}: missing NLDAS columns {sorted(missing)}; found {list(data.columns)}')
        data = data[MET_FEATURES].apply(pd.to_numeric, errors='raise')
        data.index = dates.rename('date')
        data = data.sort_index()
        self.nldas_cache[key] = data
        return data

    def get_features_for_date(self, site_id, target_date):
        """Return the float32 [lookback_days, 7] weather window ending on target_date, or None.

        None if the site has no forcing file, a day of the window is missing, or a value is not finite
        after the gaps are filled.
        """
        mapping = self.site_to_coord.get(str(site_id))
        if mapping is None:
            return None
        data = self.load_nldas_file(mapping['coord_key'], mapping['folder'])
        if data is None:
            return None
        target = pd.Timestamp(target_date)
        start = target - pd.Timedelta(days=self.lookback_days - 1)
        period = data.loc[start:target]
        expected_dates = pd.date_range(start, target, freq='D')
        if not period.index.equals(expected_dates):
            return None
        # NaNs are filled forward, then backward, within the window
        values = period[MET_FEATURES].ffill().bfill().to_numpy(dtype=np.float32)
        return values if np.isfinite(values).all() else None
