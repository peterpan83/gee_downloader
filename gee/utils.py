import os
import pickle
import sys

import requests
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import glob
import shutil
import numpy as np
from scipy.ndimage import zoom

import ee
import rasterio
from rasterio.transform import Affine
from shapely.geometry import MultiPolygon, Polygon, box, shape

from utils import merge_tifs, mosaic_tifs
from .exceptions import (DownloadDirIncompleteError, NoGoodTifsError, NoEEIntersectionBandsError,
                         OldFormat, GsutilError, BigQueryError, InsufficientAOICoverageError)

import logging

def gen_subcells(cell_geometry: MultiPolygon, x_step=0.1, y_step=0.1, x_overlap=None, y_overlap=None):
    '''
    because the maximum number of pixels and dimensions of extent that can be downloaded from
    GEE are limited, the big extent has be grided by the x_step (longitude) and y_step (latitude) parameters.
    '''
    x_overlap = x_overlap if x_overlap is not None else x_step * 0.2
    y_overlap = y_overlap if y_overlap is not None else y_step * 0.2
    bounds = cell_geometry.bounds
    # print(bounds)
    _x = (bounds[0],)
    x = []
    while True:
        if (_x[0] + x_step) > bounds[2]:
            _x = _x + (bounds[2],)
            x.append(_x)
            break
        else:
            _x = _x + (_x[0] + x_step,)
            x.append(_x)
            _x = (_x[1] - x_overlap,)
    _y = (bounds[1],)
    y = []
    while True:
        if (_y[0] + y_step) >= bounds[3]:
            _y = _y + (bounds[3],)
            y.append(_y)
            break
        else:
            _y = _y + (_y[0] + y_step,)
            y.append(_y)
            _y = (_y[1] - y_overlap,)
    # print(x, y)
    return x, y


_RETRY_STATUS = {429, 500, 502, 503, 504}
_EE_LOCK = threading.Lock()     ## Earth Engine API calls one at a time; the pixel GETs (the slow part) run in parallel


def footprint_of(info):
    '''The image's footprint (shapely, lon/lat) from its getInfo() dict, or None.'''
    fp = (info.get('properties') or {}).get('system:footprint')
    if not fp:
        return None
    try:
        geom = Polygon(fp['coordinates']) if fp.get('type') == 'LinearRing' else shape(fp)
        return geom if geom.is_valid else geom.buffer(0)
    except Exception:
        return None


def _fetch_cell(img, bands_c, ee_c, resolution, o_f, retries=4):
    '''One sub-cell of one image -> o_f. Returns None, or the error after the retries.

    Busy / server errors (429, 5xx, transient Earth Engine errors) are retried with a back-off, so running several
    requests at once does not punch holes into the mosaic when Earth Engine pushes back. The file is written under a
    temporary name first: a half-written .tif never looks like a finished sub-cell.'''
    err = None
    for attempt in range(retries):
        try:
            with _EE_LOCK:
                url = img.getDownloadURL({
                    'name': 'multi_band',
                    'bands': bands_c,
                    'region': ee_c,
                    'scale': resolution,
                    'filePerBand': False,
                    'format': 'GEO_TIFF'})
            response = requests.get(url, timeout=600)
        except Exception as e:
            err = str(e)
            if 'request size' in err.lower() or 'must be less than' in err.lower():
                return err                          ## too large: retrying cannot help
        else:
            if response.status_code == 200:
                tmp = o_f + '.part'
                with open(tmp, 'wb') as f:
                    f.write(response.content)
                try:
                    fix_raster_upsidedown(tmp, output_tif=tmp)
                except Exception as e:
                    os.remove(tmp)
                    return f'fix_raster_upsidedown error {e}'
                os.replace(tmp, o_f)
                return None
            ## an error body written straight to a .tif used to fail later and silently
            ## leave a hole in the mosaic; say which cell failed and why instead
            err = f'HTTP {response.status_code}: {response.text[:200]}'
            if response.status_code not in _RETRY_STATUS:
                return err
        time.sleep(min(60.0, 2.0 * 2 ** attempt + random.random()))
    return err


def download_images_roi(images: ee.ImageCollection, grids, save_dir, bands=None, resolution=10, image_transform=None,
                        threads=1, cell_ids=None, use_footprint=False, pixel_type=None, failed=None, need=None):
    '''
    @grids ee_small_cells and ee_small_cells_box
    @bands, for s2 ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B10', 'B11', 'QA60']
    @image_transform, optional ee.Image -> ee.Image function applied right after each image is
    fetched by id, before band introspection/selection. Used to derive computed bands (e.g. the
    S1 VV/VH ratio) that don't exist on the raw source image.
    @threads, how many sub-cells are downloaded at the same time (1 = one after another, as before)
    @cell_ids, only these sub-cells (indices into grids); None = all
    @use_footprint, skip the sub-cells outside an image's footprint (they only ever gave empty files)
    @need, optional shapely geometry (lon/lat) of what is really wanted (e.g. the union of the AOIs of a date): each
    request is shrunk to the bounding box of sub-cell x need x the image's footprint, so a sub-cell overlapping one AOI
    corner or the edge of a granule no longer asks for its whole box
    @failed, a list: (image name, sub-cell index) of every request that failed is appended to it
    @pixel_type, 'uint16' casts the image before the request (Sentinel-2 L1C/L2A are uint16 already: it makes sure
    the request size matches the pixel budget the grid was made for)

    A sub-cell whose file is already in save_dir is not downloaded again, so a rerun only fetches what failed.
    '''
    ee_small_cells, ee_small_cells_box = grids
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    features = images.getInfo()['features']            ## once: it used to be asked again for every image
    img_count = len(features)
    infos = {}
    for feat in features:
        _id = feat['id']
        _id_name = _id.split('/')[-1]
        pf = os.path.join(save_dir, f'{_id_name}_info.pickle')
        if os.path.exists(pf):
            with open(pf, 'rb') as f:
                infos[_id] = pickle.load(f)
            continue
        img = ee.Image(_id)
        if image_transform is not None:
            img = image_transform(img)
        info = img.getInfo()
        with open(pf, 'wb') as f:
            pickle.dump(info, f, pickle.HIGHEST_PROTOCOL)
        infos[_id] = info

    bands_all = None
    for info in infos.values():
        bands_all = set([_['id'] for _ in info['bands']]) if bands_all is None \
            else bands_all.intersection(set([_['id'] for _ in info['bands']]))
    if bands_all is None:
        bands_all = set()
    if bands is None:
        bands = sorted(list(bands_all))
        bands_c = bands.copy()
    else:
        bands_c = bands.copy()
        for _ in bands:
            if _ not in bands_all:
                bands_c.remove(_)
    if len(bands_c) == 0 or bands_c==['angle']:
        raise NoEEIntersectionBandsError()

    ### download
    todo = []
    ids = range(len(ee_small_cells)) if cell_ids is None else cell_ids
    for feat in features:
        _id = feat['id']
        _id_name = _id.split('/')[-1]
        img = ee.Image(_id)
        if image_transform is not None:
            img = image_transform(img)
        if pixel_type == 'uint16':
            img = img.select(bands_c).toUint16()
        fp = footprint_of(infos[_id]) if use_footprint else None
        name = _id_name
        if name.find('_') < 0:
            name = '00_'+name
        for j in ids:
            sub = box(*ee_small_cells_box[j])
            if fp is not None and not fp.intersects(sub):
                continue
            o_f = os.path.join(save_dir, name + '_' + str(j) + '.tif')
            if os.path.exists(o_f):
                continue
            ee_c, ee_c_b = ee_small_cells[j], ee_small_cells_box[j]
            if need is not None or fp is not None:
                part = sub
                if need is not None:
                    part = part.intersection(need)
                if fp is not None and not part.is_empty:
                    part = part.intersection(fp)
                if part.is_empty or part.area == 0:
                    continue
                ## a 0.0005 deg (~50 m) margin: the request is snapped to the image's pixel grid
                b = part.buffer(0.0005).envelope.intersection(sub).bounds
                ee_c, ee_c_b = ee.Geometry.Rectangle(list(b)), list(b)
            todo.append((img, ee_c, ee_c_b, j, o_f, name))

    t0 = time.time()
    def _one(task):
        img, ee_c, ee_c_b, j, o_f, name = task
        err = _fetch_cell(img, bands_c, ee_c, resolution, o_f)
        if err is not None:
            print(f'cell {j} {ee_c_b}: {err}', flush=True)
            if failed is not None:
                failed.append((name, j))
        return err is None
    if threads > 1 and len(todo) > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            ok = list(pool.map(_one, todo))
    else:
        ok = [_one(t) for t in todo]
    if todo:
        print(f'downloaded {sum(ok)}/{len(todo)} sub-cells of {img_count} image(s) in {time.time() - t0:.1f} s '
              f'({threads} at a time)', flush=True)

    return 1, bands_c


def extract_id_from_info(self, pickle_file):
    with open(pickle_file,'rb') as f:
        info = pickle.load(f)
    return info['id'].split('/')[-1]


def _has_valid_pixels(tif, fill=0):
    '''
    True as soon as one finite, non-nodata pixel is found. Reads block by block so a tile
    with data near the top costs almost nothing.
    '''
    try:
        with rasterio.open(tif) as src:
            for _, window in src.block_windows(1):
                block = src.read(window=window, masked=True)
                data = block.filled(fill) if np.ma.isMaskedArray(block) else block
                if np.issubdtype(data.dtype, np.floating):
                    if np.any(np.isfinite(data) & (data != fill)):
                        return True
                elif np.any(data != fill):
                    return True
    except Exception as e:
        print(f'unreadable tile {os.path.basename(tif)}: {e}')
        return False
    return False


def select_tifs_with_data(download_dir, pattern='*_*_*.tif', expected_cells=None):
    '''
    Keep the grid cells that actually carry pixels, and say out loud what was dropped.

    Replaces a file-size heuristic (drop anything under 1KB per band) that used compressed
    size as a proxy for emptiness. That proxy cut both ways: a sparse but valid tile could
    fall under the threshold and be discarded, an empty uncompressed one could pass it, and
    since the threshold scaled with band count the same acquisition merged to different
    extents for a 3-band and a 16-band asset.
    '''
    tifs = sorted(glob.glob(os.path.join(download_dir, pattern)))
    kept = [_ for _ in tifs if _has_valid_pixels(_)]

    name = os.path.basename(os.path.normpath(download_dir))
    if len(kept) < len(tifs):
        print(f'{name}: {len(tifs) - len(kept)}/{len(tifs)} downloaded cells hold no valid pixel '
              f'(outside the acquisition footprint), leaving them out of the mosaic')
    if expected_cells is not None:
        cells = {os.path.splitext(_)[0].rsplit('_', 1)[-1] for _ in tifs}
        if len(cells) < expected_cells:
            print(f'{name}: only {len(cells)}/{expected_cells} grid cells produced a file, '
                  f'{expected_cells - len(cells)} download(s) failed - the mosaic will have holes')
    return kept


def merge_download_dir(download_dir,
                       output_f,
                       descriptions_meta,
                       descriptions,
                       dst_crs=None,
                       bandnames=None,
                       remove_temp = True,
                       RGB = False,
                       min_max = (None, None),
                       aoi_bounds = None,
                       min_aoi_coverage = 0.0,
                       expected_cells = None,
                       **extra_info):

    tifs = select_tifs_with_data(download_dir, pattern='*_*_*.tif', expected_cells=expected_cells)

    if len(tifs) < 1:
        raise DownloadDirIncompleteError(download_dir)
    # dst_crs = 'EPSG:4326'
    ret, dst_crs, coverage = merge_tifs(tifs, output_f, descriptions=':'.join(descriptions),
                         descriptions_meta=descriptions_meta,
                              bandnames=bandnames,
                              dst_crs=dst_crs,
                              RGB = RGB,
                              min_max = min_max,
                              aoi_bounds = aoi_bounds,
                              min_aoi_coverage = min_aoi_coverage,
                              **extra_info)

    if ret == 1 and remove_temp:
        shutil.rmtree(download_dir)
    if ret == -1:  ## no good tifs found in the temp dir, and it casue the failure of merging
        raise NoGoodTifsError(download_dir)
    if ret == -2:  ## the acquisition barely touches the AOI, nothing was written
        if remove_temp:
            shutil.rmtree(download_dir)
        raise InsufficientAOICoverageError(coverage, min_aoi_coverage)
    return dst_crs


def merge_download_dir_obsgeo(func_obsgeo, download_dir,
                       output_f,
                       descriptions_meta,
                       descriptions,
                       dst_crs=None,
                       bandnames=None,
                       remove_temp = True,
                       aoi_bounds = None,
                       min_aoi_coverage = 0.0,
                       expected_cells = None,
                       **extra_info):

    info_pickels = glob.glob(os.path.join(download_dir, "*.pickle"))

    output_f_ts = [] ## save the merged tif files for the same tiles, and these files will be further merged
    for pickle_file in info_pickels:
        try:
            sza, vza, phi, transform_60,epsg_crs = func_obsgeo(pickle_file)
            # meta = {"driver": "GTiff",
            #  "height": sza.shape[0],
            #  "width": sza.shape[1],
            #  "transform": transform_60,
            #  "count": 1,
            #  "crs": epsg_crs,
            # "dtype": rasterio.float32
            #  }
            # with rasterio.open(pickle_file.replace('_info.pickle', '_sza_60.tif'), 'w', **meta) as src:
            #     src.write(sza, 1)


        except OldFormat as e:
            print(e)
            continue
        except GsutilError as e:
            print(e)
            continue
        except BigQueryError as e:
            ## no granule metadata (usually expired credentials) - the pixels are already
            ## downloaded, so fall through to the scene-mean geometry rather than losing them
            print(e)
            continue



        tilename = os.path.basename(pickle_file).split('_')[-2]

        tifs = select_tifs_with_data(download_dir, pattern=f'*_{tilename}_*.tif')
        if len(tifs) < 1:
            ## this granule contributes nothing to the AOI; other granules of the same
            ## date still can, so carry on rather than failing the whole acquisition
            print(f'{tilename}: no cell with valid pixels, skipping this granule')
            continue

        output_f_t = '_'.join(tifs[0].split('_')[:-1])+'.tif'

        mosaic, transform_img, dst_crs = mosaic_tifs(tifs, dst_crs=dst_crs)

        ########## debug ################
        # meta = {"driver": "GTiff",
        #  "height": sza.shape[0],
        #  "width": sza.shape[1],
        #  "transform": transform_60,
        #  "count": 1,
        #  "crs": epsg_crs,
        # "dtype": rasterio.float32
        #  }
        # with rasterio.open(output_f_t.replace('.tif', '-GEO.tif'), 'w', **meta) as dst:
        #     dst.write(sza, 1)
        # meta = {"driver": "GTiff",
        #  "height": mosaic.shape[1],
        #  "width": mosaic.shape[2],
        #  "transform": transform_img,
        #  "count": 1,
        #  "crs": dst_crs,
        # "dtype": rasterio.float32
        #  }
        # with rasterio.open(output_f_t, 'w', **meta) as dst:
        #     dst.write(mosaic[2],1)
        ########## debug ################


        ulx_img, uly_img, resolution_img = transform_img[2], transform_img[5], transform_img[0]
        nrows_img, ncols_img = mosaic.shape[1], mosaic.shape[2]

        ## extend the extent by adding two pixels 120m for the interpolation after
        i_col, i_row = ~transform_60*(ulx_img-120, uly_img+120)
        # i_col, i_row = max(int(np.round(i_col)), 0), max(int(np.round(i_row)), 0)

        i_col, i_row = int(np.round(i_col)), int(np.round(i_row))

        ncols_img_60 = int(np.ceil(ncols_img * resolution_img /60.0))+2
        nrows_img_60 = int(np.ceil(nrows_img * resolution_img /60.0))+2
        # e_col,e_row = min(ncols_img_60+i_col, sza.shape[1]-1),  min(nrows_img_60+i_row, sza.shape[0]-1)

        e_col, e_row = ncols_img_60 + i_col, nrows_img_60 + i_row

        ### interpolate to the resolution of the image

        # if e_row >= sza.shape[0]-2 or e_col >= sza.shape[1]-2:
        #     continue

        pad_above, pad_left, pad_bottom, pad_right = min(0, i_row), min(0, i_col), max(e_row - sza.shape[0], 0), max(e_col- sza.shape[1], 0)
        pad_width = max(np.abs(pad_above), np.abs(pad_left), np.abs(pad_bottom), np.abs(pad_right))



        sza = np.pad(sza, pad_width=pad_width, mode='edge')[i_row + pad_width: e_row + pad_width, i_col + pad_width:e_col + pad_width]
        vza = np.pad(vza, pad_width=pad_width, mode='edge')[i_row+pad_width: e_row+pad_width, i_col+pad_width:e_col+pad_width]
        phi = np.pad(phi, pad_width=pad_width, mode='edge')[i_row+pad_width: e_row+pad_width, i_col+pad_width:e_col+pad_width]


        sza_img = zoom(sza, 60.0/resolution_img, mode='nearest')
        # sza_img[(sza_img>sza.max()) | (sza_img<sza.min())] = 0

        vza_img = zoom(vza, 60.0 / resolution_img, mode='nearest')
        # vza_img[(vza_img>vza.max()) | (vza_img<vza.min())] = 0

        phi_img = zoom(phi, 60.0 / resolution_img, mode='nearest')
        # phi_img[(phi_img>phi.max()) | (phi_img<phi.min())] = 0

        ulx_new, uly_new = transform_60*(i_col, i_row)

        transform_new = Affine(resolution_img, 0.0, ulx_new, 0.0, -resolution_img, uly_new)

        i_col_img,  i_row_img = ~transform_new * (ulx_img, uly_img)
        i_col_img, i_row_img = int(np.round(i_col_img)), int(np.round(i_row_img))

        ## to avoid the extent of sza_img_new exceeds sza_img
        sza_img_new = np.pad(sza_img, pad_width=2, mode='edge')[i_row_img+2: i_row_img+nrows_img+2, i_col_img+2:i_col_img+ncols_img+2]
        vza_img_new = np.pad(vza_img, pad_width=2, mode='edge')[i_row_img+2: i_row_img + nrows_img+2, i_col_img+2:i_col_img + ncols_img+2]
        phi_img_new = np.pad(phi_img, pad_width=2, mode='edge')[i_row_img+2: i_row_img + nrows_img+2, i_col_img+2:i_col_img + ncols_img+2]

        # meta = {"driver": "GTiff",
        #         "height": sza_img_new.shape[0],
        #         "width": sza_img_new.shape[1],
        #         "transform": transform_img,
        #         "count": 1,
        #         "crs": epsg_crs,
        #         "dtype": rasterio.float32
        #         }
        # with rasterio.open(pickle_file.replace('_info.pickle', '_sza_aoi_10.tif'), 'w', **meta) as src:
        #     src.write(sza_img_new, 1)



        if sza_img_new.shape != (mosaic[0].shape[0], mosaic[0].shape[1]):
            continue

        meta = {"driver": "GTiff",
         "height": nrows_img,
         "width": ncols_img,
         "transform": transform_img,
         "count": mosaic.shape[0] + 3,
         "crs": dst_crs,
        "dtype": rasterio.float32
         }

        obs_geo_arr = np.full((3,) + mosaic[0].shape, 0, dtype=np.float32)
        # valid_mask = mosaic[2] > 0
        # obs_geo_arr[0, valid_mask] = sza_img_new[valid_mask]
        # obs_geo_arr[1, valid_mask] = vza_img_new[valid_mask]
        # obs_geo_arr[2, valid_mask] = phi_img_new[valid_mask]

        obs_geo_arr[0] = sza_img_new
        obs_geo_arr[1] = vza_img_new
        obs_geo_arr[2] = phi_img_new


        mosaic = np.vstack([mosaic, obs_geo_arr])
        with rasterio.open(output_f_t, 'w', **meta) as dst:
            dst.write(mosaic)

        output_f_ts.append(output_f_t)
    if len(output_f_ts) > 0:
        bandnames += ['sza', 'vza', 'phi']
    else:
        logging.warning('OBSGEO is not available, using the mean values for the entire scene!')
        output_f_ts = select_tifs_with_data(download_dir, pattern='*.tif',
                                            expected_cells=expected_cells)

    if len(output_f_ts) < 1:
        raise DownloadDirIncompleteError(download_dir)

    ret, dst_crs, coverage = merge_tifs(output_f_ts, output_f, descriptions=':'.join(descriptions),
                              descriptions_meta=descriptions_meta,
                              bandnames=bandnames,
                              dst_crs=dst_crs,
                              aoi_bounds=aoi_bounds,
                              min_aoi_coverage=min_aoi_coverage,
                              **extra_info)

    if ret == 1 and remove_temp:
        shutil.rmtree(download_dir)
        # print(meta_img)
    if ret == -1:
        raise NoGoodTifsError(download_dir)
    if ret == -2:
        if remove_temp:
            shutil.rmtree(download_dir)
        raise InsufficientAOICoverageError(coverage, min_aoi_coverage)
    return dst_crs


def fix_raster_upsidedown(input_tif, output_tif):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio import Affine

    upsidedown = False
    try:
        with rasterio.open(input_tif) as src:
            profile = src.profile
            # Ensure transform has negative y pixel size
            transform = src.transform
            if transform.e > 0:  # y pixel size
                e = transform.e *(-1)
                f = transform.f + (src.height * transform.e)
                transform = Affine(a=transform.a, b=transform.b, c=transform.c,
                               d=transform.d, e=e, f=f)
                upsidedown = True
                data = src.read(
                    out_shape=(src.count, src.height, src.width),
                    resampling=Resampling.nearest
                )
    except Exception as e:
        raise (e)

    if upsidedown:
        profile.update(transform=transform)
        with rasterio.open(output_tif, "w", **profile) as dst:
            dst.write(data[:, ::-1, :])

