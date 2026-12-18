import os, glob, sys, math, shutil, time, pickle
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import pandas as pd
import rasterio
import pendulum

import ee
import gee
from shapely.geometry import box
from shapely.ops import unary_union
from .utils import (gen_subcells,
                    download_images_roi,
                    footprint_of,
                    merge_download_dir,
                    merge_download_dir_obsgeo)
from .exceptions import NoEEImageFoundError, EEImageOverlayError, NoEEIntersectionBandsError
from downloader import Downloader

def _pixel_type(config_asset):
    """'uint16' when the asset is declared 2 bytes a pixel (the request is cast to it), else None (as it comes)."""
    return 'uint16' if int(config_asset.get('pixel_bytes', 4) or 4) == 2 else None


def _merge_cell(job):
    """Cut one AOI out of a date downloaded for many (group_by_date): runs in a worker process.

    `cell_dir` holds links to the date's sub-cell files and image info that touch this AOI, laid out exactly like the
    per-AOI download folder, so the same merge code makes the same file. Returns (aoi name, output file or None, message)."""
    (asset, aoi_name, cell_dir, save_dir, resolution, bands, obs_geo_pixel, aoi_bounds, min_aoi_coverage, rgb,
     min_max, mtd_cache_dir) = job
    gee.s2.MTD_CACHE_DIR = mtd_cache_dir          ## a spawned worker starts with the module default
    try:
        if not hasattr(gee, f'get_descriptions_{asset}'):
            return aoi_name, None, f'no description function for {asset}'
        prefix, acquisition_time, des, des_meta = getattr(gee, f'get_descriptions_{asset}')(cell_dir)
        output_f = os.path.join(save_dir, f'{str.upper(asset)}_{acquisition_time}_{aoi_name}_{resolution}m.tif')
        if obs_geo_pixel:
            merge_download_dir_obsgeo(func_obsgeo=getattr(gee, f'get_obsgeo_{asset}'), download_dir=cell_dir,
                                      output_f=output_f, dst_crs=None, descriptions=des, descriptions_meta=des_meta,
                                      bandnames=list(bands), remove_temp=True, aoi_bounds=aoi_bounds,
                                      min_aoi_coverage=min_aoi_coverage, expected_cells=None)
        else:
            merge_download_dir(download_dir=cell_dir, output_f=output_f, dst_crs=None, descriptions=des,
                               descriptions_meta=des_meta, bandnames=list(bands), remove_temp=True, RGB=rgb,
                               min_max=min_max, aoi_bounds=aoi_bounds, min_aoi_coverage=min_aoi_coverage,
                               expected_cells=None)
        return aoi_name, output_f, ''
    except Exception as e:
        shutil.rmtree(cell_dir, ignore_errors=True)
        return aoi_name, None, f'{type(e).__name__}: {e}'


def _prefetch_obsgeo(job):
    """A granule's viewing / solar angles, computed once into the shared cache (worker process)."""
    asset, pf, mtd_cache_dir = job
    gee.s2.MTD_CACHE_DIR = mtd_cache_dir
    try:
        getattr(gee, f'get_obsgeo_{asset}')(pf)
        return None
    except Exception as e:
        return f'{os.path.basename(pf)}: no granule metadata yet ({e})'


def _link(src, dst):
    try:
        os.symlink(os.path.abspath(src), dst)
    except FileExistsError:
        pass


class GEEDownloader(Downloader):
    def __init__(self, **config):
        project_id = config['global']['project_id']
        ## a service-account key (JSON) given by the caller - e.g. a web platform running each user's downloads on that
        ## user's own Earth Engine project - wins over the machine's `earthengine authenticate` login
        key_file = config['global'].get('service_account_key') or os.environ.get('GEE_SERVICE_ACCOUNT_KEY')
        try:
            if key_file:
                ee.Initialize(ee.ServiceAccountCredentials(None, key_file=key_file), project=project_id)
            else:
                ee.Initialize(project=project_id)
        except Exception as e:
            ## never start an interactive login here: this runs unattended (batch, web worker)
            print(f'EE_INIT_ERROR: {e}', flush=True)
            print('Earth Engine login failed: run `earthengine authenticate` on this machine, or give a service-account key '
                  '(GLOBAL/GEE service_account_key or $GEE_SERVICE_ACCOUNT_KEY)', flush=True)
            sys.exit(3)
        super(GEEDownloader, self).__init__(**config)

        ## an overpass clipping one corner of the AOI produces a mostly empty file that is
        ## easy to mistake for a full scene; percent of the AOI that must carry pixels for
        ## the merged file to be written at all. 0 keeps every acquisition.
        self.min_aoi_coverage = float(config['global'].get('min_aoi_coverage', 0) or 0) / 100.0

        g = config['global']
        ## the per-scene cloud / snow-ice statistics (an Earth Engine reduction over the AOI, 10-15 s a scene) only
        ## decide whether to skip a date; with both thresholds at 100 nothing is ever skipped, so they are not computed
        ## (auto). true / false force it.
        skip = str(g.get('skip_scene_stats', 'auto')).strip().lower()
        self.skip_scene_stats = (self.cloud_percentage_threshold >= 100 and self.snow_ice_percentage_threshold >= 100) \
            if skip == 'auto' else skip in ('true', '1', 'yes')
        ## sub-cells downloaded at the same time (Earth Engine serves each request in a few seconds, one after another
        ## was most of the time); 1 = as before
        self.download_threads = max(1, int(g.get('download_threads', 1) or 1))
        ## skip sub-cells outside each image's footprint (they only gave empty files)
        self.use_footprint = str(g.get('use_footprint', True)).strip().lower() in ('true', '1', 'yes')
        ## with a date_csv: download each date ONCE for all AOIs of that date, then cut every AOI from it, instead of
        ## one download per AOI and date (neighbouring AOIs share their acquisitions and overlap). Needs
        ## skip_scene_stats (the statistics are per AOI); otherwise the per-AOI path is used.
        self.group_by_date = str(g.get('group_by_date', False)).strip().lower() in ('true', '1', 'yes')
        ## processes cutting the AOIs out of a date (group_by_date)
        self.merge_workers = max(1, int(g.get('merge_workers', 1) or 1))
        ## shared cache of the Sentinel-2 granule metadata (MTD_TL.xml, viewing / solar angles) by product id
        mtd_cache = g.get('mtd_cache_dir')
        if mtd_cache:
            os.makedirs(mtd_cache, exist_ok=True)
            gee.s2.MTD_CACHE_DIR = str(mtd_cache)


    def __create_cells_single(self, resolution, bandnumber, pixel_bytes=4, bounds=None):
        # resolution = int(config['resolution'])
        ## GEE's getDownloadURL enforces a 50331648-byte (48MB) request cap. Request payload
        ## scales with cell AREA (edge^2) * bandnumber, not linearly with 1/bandnumber, so the
        ## cell edge (in degrees) must come from a pixel budget rather than a flat ratio -
        ## otherwise low band-count assets (e.g. 3-band RGB) get oversized cells that exceed
        ## the request cap outright (see NEEDS-review-if-changed: GEE 50331648-byte limit).
        ## pixel_bytes: what the asset's pixels are; 4 (float32) is the safe default, Sentinel-2 L1C is uint16 = 2 (the
        ## request is cast to it so the budget holds).
        max_request_bytes = 40 * 1024 * 1024  # headroom under the 50331648-byte cap
        ## measured: Earth Engine counts every pixel of every band as its type's size + 1 byte (the mask):
        ## uint8 2, uint16 3, float32 5. The old flat 4 was right for uint16 only by luck.
        bytes_per_pixel_band = pixel_bytes + 1
        meters_per_degree = 111320
        ## 0.9: the request comes back in the image's UTM grid, whose bounding box of a lon/lat box is a little larger
        max_pixel_edge = 0.9 * (max_request_bytes / (bandnumber * bytes_per_pixel_band)) ** 0.5
        y_step = max_pixel_edge * resolution / meters_per_degree
        bounds = bounds if bounds is not None else self.aoi_geo.bounds
        ## a degree of longitude is cos(lat) times shorter: at 63 N the boxes used to be 2.2 times narrower than allowed.
        ## The latitude closest to the equator is where a degree is widest.
        lat_ref = 0.0 if bounds[1] <= 0 <= bounds[3] else min(abs(bounds[1]), abs(bounds[3]))
        x_step = y_step / max(math.cos(math.radians(lat_ref)), 0.2)

        print(f'GEE cell size for res:{resolution}, band num: {bandnumber}, {pixel_bytes} B:', x_step, y_step)
        xs, ys = gen_subcells(box(*bounds), x_step=x_step, y_step=y_step)
        ee_small_cells = [ee.Geometry.Rectangle([x[0], y[0], x[1], y[1]]) for x in xs for y in ys]
        ee_small_cells_box = [([x[0], y[0], x[1], y[1]]) for x in xs for y in ys]
        return (ee_small_cells, ee_small_cells_box)


    @staticmethod
    def _grid_key(config_asset):
        band_num = len(config_asset['include_bands'].split(','))
        return f"{band_num}_{int(config_asset['resolution'])}_{int(config_asset.get('pixel_bytes', 4) or 4)}"

    def __create_cells(self):
        self.cells_dic = {}
        for prefix in self.asset_dic['image_collection']:
            sensor_type = self.asset_dic['image_collection'][prefix]['sensor_type']
            config = self.asset_dic['image_collection'][prefix]['config']
            for asset in config:
                if asset == 'extral_info':
                    continue
                res = int(config[asset]['resolution'])
                band_num = len(config[asset]['include_bands'].split(','))
                key = self._grid_key(config[asset])
                if key not in self.cells_dic:
                    self.cells_dic[key] = self.__create_cells_single(
                        resolution=res, bandnumber=band_num, pixel_bytes=int(config[asset].get('pixel_bytes', 4) or 4))


    def run(self):
        if self.group_by_date and self.date_df is not None and self.mode == 'download':
            if self.skip_scene_stats:
                return self._run_by_date()
            print('group_by_date needs skip_scene_stats (the statistics are per AOI): downloading AOI by AOI')
        for i, row in self.proj_gdf.iterrows():
            self.aoi_geo = row['geometry']
            if self.aoi_geo.type not in ['Polygon', 'MultiPolygon']:
                raise ValueError('only Polygon or MultiPolygon is supported for the aoi')
            self.aoi_name = str(row['name']) if 'name' in row else str(i)

            self.aoi_bounds = self.aoi_geo.bounds

            if self.aoi_bounds[3]>77.2 or self.aoi_bounds[1]<-55.8:
                self.water_mask = False
            else:
                self.water_mask = True

            self.aoi_rect_ee = ee.Geometry.Rectangle(self.aoi_bounds)

            self.__create_cells()

            if self.date_df is not None:
                self.date_downloading = self.date_df[self.date_df['name'] == self.aoi_name]['date'].values
                if self.date_downloading.shape[0] < 1:
                    print(f'no date found for aoi {self.aoi_name}')
                    continue
                self.date_downloading = [pendulum.from_format(str(_), 'YYYYMMDD') for _ in self.date_downloading]

            else:
                self.date_downloading = []
                for _s, _e in self.date_ranges:
                    self.date_downloading.extend(_s.diff(_e).range('days'))


            self.download_imagecollection()

    def _run_by_date(self):
        """group_by_date: every date of the date_csv is downloaded ONCE over all AOIs of that date (only the sub-cells
        that touch one of them and the image's footprint), then each AOI is cut from it by the same merge as the
        per-AOI path, in `merge_workers` processes. Output files, names and tags are the per-AOI ones."""
        aoi = {str(r['name']): r['geometry'] for _, r in self.proj_gdf.iterrows()}
        df = self.date_df[self.date_df['name'].isin(aoi)]
        dates = sorted(df['date'].unique())
        print(f'{len(df)} AOI-dates on {len(dates)} dates (group_by_date, {self.download_threads} downloads and '
              f'{self.merge_workers} merges at a time)', flush=True)
        ctx = mp.get_context('spawn')       ## the parent holds Earth Engine / HTTP threads: never fork it
        pool = ProcessPoolExecutor(max_workers=self.merge_workers, mp_context=ctx) if self.merge_workers > 1 else None
        try:
            for prefix, coll in self.asset_dic['image_collection'].items():
                if coll['sensor_type'] != 'optical':
                    print(f'group_by_date: {prefix} is not optical, skipped')
                    continue
                for asset, config_asset in coll['config'].items():
                    if asset == 'extral_info':
                        continue
                    for d in dates:
                        names = sorted(df.loc[df['date'] == d, 'name'].unique())
                        self._download_date_assets(asset, config_asset, pendulum.from_format(str(d), 'YYYYMMDD'),
                                                   {n: aoi[n] for n in names}, pool)
        finally:
            if pool is not None:
                pool.shutdown()

    def _out_glob(self, config_asset, asset, aoi_name, date, resolution):
        save_dir = os.path.join(self.save_dir, config_asset['save_dir'], config_asset['anonym'], str(aoi_name),
                                str(date.year))
        return save_dir, glob.glob(os.path.join(save_dir,
                                                f"{str.upper(asset)}_{date.format('YYYYMMDD')}*{aoi_name}_{resolution}m.tif"))

    def _download_date_assets(self, asset, config_asset, date, aois, pool):
        s_d, e_d = date.format('YYYY-MM-DD'), (date + pendulum.duration(days=1)).format('YYYY-MM-DD')
        bands = [str.strip(_) for _ in config_asset['include_bands'].split(',')]
        resolution = int(config_asset['resolution'])
        obs_geo_pixel = str(config_asset.get('obs_geo_pixel', False)).strip().lower() == 'true'
        rgb = asset.find('rgb') > -1
        min_max = (float(config_asset['vmin']), float(config_asset['vmax'])) if rgb else (None, None)

        todo = {n: g for n, g in aois.items() if not self._out_glob(config_asset, asset, n, date, resolution)[1]}
        if not todo:
            print(f'{s_d}, {asset}: all {len(aois)} AOIs exist, skip downloading', flush=True)
            return
        t0 = time.time()
        rects = {n: box(*g.bounds) for n, g in todo.items()}
        union = unary_union(list(rects.values()))
        ub = union.bounds
        grids = self.__create_cells_single(resolution=resolution, bandnumber=len(bands),
                                           pixel_bytes=int(config_asset.get('pixel_bytes', 4) or 4), bounds=ub)
        cell_boxes = [box(*b) for b in grids[1]]
        cell_ids = [j for j, b in enumerate(cell_boxes) if b.intersects(union)]

        region = ee.Geometry.Rectangle(list(ub))
        images = ee.ImageCollection(config_asset['source']).filterDate(s_d, e_d).filterBounds(region)
        if len(images.getInfo()['features']) == 0:
            print(f'{s_d}, {asset}: No image found!', flush=True)
            return
        print(f'{s_d}, {asset}: {len(todo)} AOIs, {len(cell_ids)} sub-cells, start downloading', flush=True)

        date_dir = os.path.join(self.save_dir, config_asset['save_dir'], config_asset['anonym'], '_bydate',
                                f'{s_d}_{os.getpid()}')
        image_transform = getattr(gee, f'get_{asset}_image_transform', None)
        try:
            failed = []
            res, bands = download_images_roi(images=images, grids=grids, save_dir=date_dir, bands=bands,
                                             resolution=resolution, image_transform=image_transform,
                                             threads=self.download_threads, cell_ids=cell_ids, use_footprint=True,
                                             pixel_type=_pixel_type(config_asset), failed=failed, need=union)
        except Exception as e:
            print(f'{s_d},{asset}:{str(e)}', flush=True)
            shutil.rmtree(date_dir, ignore_errors=True)
            return
        t_dl = time.time() - t0

        ## the granules (images) of the date, their footprint and their sub-cell files
        granules = []
        for pf in sorted(glob.glob(os.path.join(date_dir, '*_info.pickle'))):
            with open(pf, 'rb') as f:
                info = pickle.load(f)
            name = os.path.basename(pf)[:-len('_info.pickle')]
            name = name if name.find('_') >= 0 else '00_' + name
            tifs = {}
            for t in glob.glob(os.path.join(date_dir, f'{name}_*.tif')):
                j = os.path.splitext(t)[0].rsplit('_', 1)[-1]
                if j.isdigit():
                    tifs[int(j)] = t
            granules.append((pf, footprint_of(info), tifs))
        if obs_geo_pixel and hasattr(gee, f'get_obsgeo_{asset}'):
            ## fetch each granule's angles once here (into the shared cache when one is set): the AOIs then reuse it
            pre = [(asset, pf, gee.s2.MTD_CACHE_DIR) for pf, _, tifs in granules if tifs]
            for msg in (pool.map(_prefetch_obsgeo, pre) if pool is not None else map(_prefetch_obsgeo, pre)):
                if msg:
                    print(msg, flush=True)

        ## an AOI touching a sub-cell that could not be downloaded is left for the next run (which fetches only the
        ## missing sub-cells): written now it would be a file with a hole that looks complete
        bad = [cell_boxes[j] for _, j in failed]
        if bad:
            print(f'{s_d}, {asset}: {len(failed)} sub-cell(s) failed, the AOIs they touch are left for a rerun', flush=True)
        jobs = []
        for n, rect in rects.items():
            if any(b.intersects(rect) for b in bad):
                continue
            save_dir, _ = self._out_glob(config_asset, asset, n, date, resolution)
            cell_dir = os.path.join(save_dir, f'{n}_{s_d}')
            shutil.rmtree(cell_dir, ignore_errors=True)
            os.makedirs(cell_dir)
            n_tifs = 0
            for pf, fp, tifs in granules:
                if fp is not None and not fp.intersects(rect):
                    continue                                    ## the per-AOI query would not have found this granule
                _link(pf, os.path.join(cell_dir, os.path.basename(pf)))
                mtd = pf.replace('_info.pickle', '_MTD_TL.xml')
                if os.path.exists(mtd):
                    _link(mtd, os.path.join(cell_dir, os.path.basename(mtd)))
                for j, t in tifs.items():
                    if cell_boxes[j].intersects(rect):
                        _link(t, os.path.join(cell_dir, os.path.basename(t)))
                        n_tifs += 1
            if n_tifs == 0:
                print(f'{s_d}, {asset}, {n}: no image covers this AOI', flush=True)
                shutil.rmtree(cell_dir, ignore_errors=True)
                continue
            jobs.append((asset, n, cell_dir, save_dir, resolution, tuple(bands), obs_geo_pixel, tuple(rect.bounds),
                         self.min_aoi_coverage, rgb, min_max, gee.s2.MTD_CACHE_DIR))

        results = list(pool.map(_merge_cell, jobs)) if pool is not None else [_merge_cell(j) for j in jobs]
        ok = 0
        for n, out, msg in results:
            if out:
                ok += 1
            else:
                print(f'{s_d}, {asset}, {n}: {msg}', flush=True)
        shutil.rmtree(date_dir, ignore_errors=True)
        print(f'{s_d}, {asset}: {ok}/{len(todo)} AOIs written (download {t_dl:.0f} s, cut {time.time() - t0 - t_dl:.0f} s)',
              flush=True)


    def download_imagecollection(self):
        '''
        start_date='2021-08-01'
        '''
        image_collection_dic = self.asset_dic['image_collection']

        for prefix in image_collection_dic:
            sensor_type = image_collection_dic[prefix]['sensor_type']

            self.info_csv = self.save_dir + '/' + f'{self.aoi_name}_imagecollection_{sensor_type}_info.csv'
            self.info_cols = image_collection_dic[prefix]['info_col']

            if not os.path.exists(self.info_csv):
                with open(self.info_csv, 'w') as f:
                    f.write(','.join(self.info_cols) + '\n')


            self.info_df = pd.read_csv(self.info_csv)
            download_func = getattr(self, f'_download_{sensor_type}')

            config =  image_collection_dic[prefix]['config']
            download_func(prefix, **config)


    def download_image(self):
        pass


    def __download_imgcoll_assets(self, date, **config):
        s_d, e_d = date.format('YYYY-MM-DD'), (date + pendulum.duration(days=1)).format('YYYY-MM-DD')
        _s_d = date.format('YYYYMMDD')

        ## to keep CRS of all the assets for the same satellite the same
        ### for example, s2_l1toa, s2_l2rgb, s2_l2surf should have the same CRS
        dst_crs = None
        for asset in config:
            config_asset = config[asset]
            if asset in ['extral_info']:
                continue
            rgb = False
            vmin, vmax = None,None
            if asset.find('rgb')>-1:
                vmin = float(config[asset]['vmin'])
                vmax = float(config[asset]['vmax'])
                rgb = True

            data_source = config[asset]['source']
            # .ini configs give the string 'True'/'true', YAML gives a bool: accept both
            obs_geo_pixel = str(config_asset.get('obs_geo_pixel', False)).strip().lower() == 'true'

            bands = [str.strip(_) for _ in config[asset]['include_bands'].split(',')]
            resolution = int(config[asset]['resolution'])

            grids = self.cells_dic.get(self._grid_key(config_asset), None)
            if grids is None:
                raise NoEEIntersectionBandsError(f'no grid found for {asset} with {len(bands)} bands and {resolution}m resolution')

            anynom = config[asset]['anonym']
            asset_savedir = config[asset]['save_dir']

            extral_info_dic = config['extral_info'] if 'extral_info' in config else {}
            cloud_per = 0 if 'cloud_percentage' not in extral_info_dic else extral_info_dic['cloud_percentage']

            save_dir = os.path.join(self.save_dir, asset_savedir, anynom, str(self.aoi_name), str(date.year))

            ofs = glob.glob(os.path.join(save_dir, f'{str.upper(asset)}_{_s_d}*{self.aoi_name}_{resolution}m.tif'))
            if len(ofs) == 1:
                if 'cloud_percentage' in extral_info_dic:

                    with rasterio.open(ofs[0],'r') as src:
                        tags = src.tags()
                        if 'cloud_percentage' in tags:
                            cloud_per_img = float(tags['cloud_percentage'])
                            if cloud_per_img == cloud_per:
                                print(f'{s_d}, {asset} exist, skip downloading')
                                continue
                else:
                    print(f'{s_d}, {asset} exist, skip downloading')
                    continue

            images = ee.ImageCollection(data_source).filterDate(s_d, e_d).filterBounds(self.aoi_rect_ee)
            if len(images.getInfo()['features']) == 0:
                print(f'{s_d}, {asset},cloud percentage: {cloud_per} No image found!')
                continue
            print(f'{s_d}, {asset}, cloud percentage: {cloud_per} Start downloading ')

            temp_dir = os.path.join(save_dir, f'{self.aoi_name}_{s_d}')
            image_transform = getattr(gee, f'get_{asset}_image_transform', None)
            try:
                res, bands = download_images_roi(images=images, grids=grids,
                                              save_dir=temp_dir,
                                              bands=bands,
                                              resolution=resolution,
                                              image_transform=image_transform,
                                              threads=self.download_threads,
                                              use_footprint=self.use_footprint,
                                              pixel_type=_pixel_type(config_asset))
            except Exception as e:
                res = -1
                print(f'{s_d},{asset}:{str(e)}')

            if res!=1:
                continue
            if not hasattr(gee, f'get_descriptions_{asset}'):
                continue
            prefix, acquisition_time, des, des_meta = getattr(gee, f'get_descriptions_{asset}')(temp_dir)
            #
            #
            output_f = os.path.join(save_dir, f'{str.upper(asset)}_{acquisition_time}_{self.aoi_name}_{resolution}m.tif')
            try:
                # extract observing geometry pixel by pixel
                if obs_geo_pixel:
                    func_get_obsgeo = getattr(gee, f'get_obsgeo_{asset}')
                    dst_crs = merge_download_dir_obsgeo(
                        func_obsgeo = func_get_obsgeo,
                        download_dir=temp_dir,
                                   output_f=output_f,
                                   dst_crs=dst_crs,
                                   descriptions=des,
                                   descriptions_meta=des_meta,
                                   bandnames=bands,
                                   remove_temp=True,
                                   aoi_bounds=self.aoi_bounds,
                                   min_aoi_coverage=self.min_aoi_coverage,
                                   expected_cells=None if self.use_footprint else len(grids[0]),
                                **extral_info_dic)

                else:
                    dst_crs = merge_download_dir(download_dir=temp_dir,
                                   output_f=output_f,
                                   dst_crs=dst_crs,
                                   descriptions=des,
                                   descriptions_meta=des_meta,
                                   bandnames=bands,
                                   remove_temp=True,
                                   RGB = rgb,
                                   min_max = (vmin,vmax),
                                   aoi_bounds=self.aoi_bounds,
                                   min_aoi_coverage=self.min_aoi_coverage,
                                   expected_cells=None if self.use_footprint else len(grids[0]),
                                   **extral_info_dic)
            except Exception as e:
                print(e)
                continue


    def _download_optical(self, prefix, **config):
        '''
        download optical image
        requires cloud percentage
        '''
        if self._target == 'water':
            dataset = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').clip(self.aoi_rect_ee)
            water_mask = dataset.select('occurrence').gt(0)
        else:
            water_mask = None

        func_cld = getattr(gee, f'get_{prefix}cld')
        func_snowice = getattr(gee, f'get_{prefix}snowice')
        if self.skip_scene_stats and self.mode == 'download':
            ## nothing would be skipped by the thresholds: download straight away, no statistics, no cloud tag
            config.pop('extral_info', None)
            for _date in self.date_downloading:
                self.__download_imgcoll_assets(date=_date, **config)
            return

        for _date in self.date_downloading:
            try:
                record = self.info_df[(self.info_df['date']==_date.format('YYYY-MM-DD')) & (self.info_df['sensor']==prefix)]
                if record.shape[0]>0:
                    cld_percentage = float(record['cloud_percentage'].values[0])
                    snowice_percentage = float(record['snow_ice_percentage'].values[0])

                else:
                    acquisition_time, snowice_percentage, cld_percentage, water_p,other_p, proids = func_snowice(_date, self.aoi_rect_ee,
                                      water_mask=water_mask,
                                      resolution=20)

                    info = {"date": _date.format('YYYY-MM-DD'),
                            "sensor": prefix,
                            "type": "optical",
                            "acquisition_time": acquisition_time,
                            "cloud_percentage": round(cld_percentage,1),
                            "snow_ice_percentage": round(snowice_percentage,1),
                            "water_percentage": round(water_p,1),
                            "other_percentage": round(other_p,1),
                            "product_ids": proids
                            }
                    print(f'{_date}, {prefix}, '
                          f'"optical", '
                          f'{acquisition_time}, '
                          f'{round(cld_percentage,1)},'
                          f'{round(snowice_percentage,1)}, '
                          f'{round(water_p,1)},'
                          f'{round(other_p,1)}',
                          proids
                          )

                    info = pd.DataFrame([info])
                    info.to_csv(self.info_csv, mode='a', header=False, index=False)


            except NoEEImageFoundError as e:
                print(e)
                continue
            except EEImageOverlayError as e:
                print(e)
                continue

            if self.mode == 'info':
                continue

            if cld_percentage > self.cloud_percentage_threshold:
                print(f'{_date}, {prefix}, cloud percentage = {round(cld_percentage,1)} > {self.cloud_percentage_threshold}. skip!')
                continue

            if snowice_percentage > self.snow_ice_percentage_threshold:
                print(f'{_date}, {prefix}, snowice percentage = {round(snowice_percentage,1)} > {self.snow_ice_percentage_threshold}. skip!')
                continue

            config.update({'extral_info':{'cloud_percentage': round(cld_percentage,1)}})
            self.__download_imgcoll_assets(date=_date, **config)


    def _download_radar(self, prefix, **config):
        '''
        does not require cloud percentage
        '''
        func_info = getattr(gee, f'get_{prefix}info')

        for _date in self.date_downloading:
            info_dic = {"date": _date.format('YYYY-MM-DD'), "sensor": prefix, "type": "radar",
                        "acquisition_time": '', 'bands': ''}
            record = self.info_df[
                (self.info_df['date'] == _date.format('YYYY-MM-DD')) & (self.info_df['sensor'] == prefix)]
            if record.shape[0] > 0:
                acquisition_time, bands  = record[['acquisition_time', 'bands']].values[0]
            else:
                acquisition_time, bands = func_info(_date, self.aoi_rect_ee)

                info_dic.update({'acquisition_time': acquisition_time, 'bands': bands})

                info_df = pd.DataFrame([info_dic])
                info_df.to_csv(self.info_csv, mode='a', header=False, index=False)

            print(
                f'{_date}, {prefix}, "radar", {acquisition_time}, {bands}')

            if self.mode == 'info':
                continue

            self.__download_imgcoll_assets(date=_date, **config)

    def _download_embedding(self, prefix, **config):
        if self._multi_year_mode:
            year_list = [_s.year for _s, _e in self.date_ranges]
        else:
            year_list = list(range(self.start_date.year, self.end_date.year + 1))

        for _year in year_list:
            s_d, e_d = f'{_year}-01-01', f'{_year+1}-01-01'
            _s_d = str(_year)

            dst_crs = None
            for asset in config:
                config_asset = config[asset]
                if asset in ['extral_info']:
                    continue
                rgb = False
                vmin, vmax = None, None
                if asset.find('rgb') > -1:
                    vmin = float(config[asset]['vmin'])
                    vmax = float(config[asset]['vmax'])
                    rgb = True

                data_source = config[asset]['source']
                bands = [str.strip(_) for _ in config[asset]['include_bands'].split(',')]
                resolution = int(config[asset]['resolution'])
                grids = self.cells_dic.get(self._grid_key(config_asset), None)
                if grids is None:
                    raise NoEEIntersectionBandsError(
                        f'no grid found for {asset} with {len(bands)} bands and {resolution}m resolution')

                anynom = config[asset]['anonym']
                asset_savedir = config[asset]['save_dir']

                extral_info_dic = config['extral_info'] if 'extral_info' in config else {}

                save_dir = os.path.join(self.save_dir, asset_savedir, anynom)

                ofs = glob.glob(os.path.join(save_dir, f'{str.upper(asset)}_{_s_d}*{self.aoi_name}_{resolution}m.tif'))
                if len(ofs) == 1:
                    print(f'{s_d}, {asset} exist, skip downloading')
                    continue

                images = ee.ImageCollection(data_source).filterDate(s_d, e_d).filterBounds(self.aoi_rect_ee)
                if len(images.getInfo()['features']) == 0:
                    print(f'{_s_d}, {asset},No image found!')
                    continue
                print(f'{_s_d}, {asset},Start downloading ')

                temp_dir = os.path.join(save_dir, f'{self.aoi_name}_{_s_d}')
                try:
                    res, bands = download_images_roi(images=images, grids=grids,
                                                     save_dir=temp_dir,
                                                     bands=bands,
                                                     resolution=resolution)
                except Exception as e:
                    res = -1
                    print(f'{s_d},{asset}:{str(e)}')

                if res != 1:
                    continue
                prefix, acquisition_time, des, des_meta = '', str(_year), [], ''
                #
                #
                output_f = os.path.join(save_dir,
                                        f'{str.upper(asset)}_{acquisition_time}_{self.aoi_name}_{resolution}m.tif')
                try:
                    dst_crs = merge_download_dir(download_dir=temp_dir,
                                                     output_f=output_f,
                                                     dst_crs=dst_crs,
                                                     descriptions=des,
                                                     descriptions_meta=des_meta,
                                                     bandnames=bands,
                                                     remove_temp=True,
                                                     RGB=rgb,
                                                     min_max=(vmin, vmax),
                                                     aoi_bounds=self.aoi_bounds,
                                                     min_aoi_coverage=self.min_aoi_coverage,
                                                     expected_cells=len(grids[0]),
                                                     **extral_info_dic)
                except Exception as e:
                    print(e)
                    continue
