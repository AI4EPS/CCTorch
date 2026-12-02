import ctypes
import json
import logging
import os
import sys
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    wait,
)
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torchvision.transforms as T
import zarr
from sklearn.cluster import DBSCAN
from torch.utils.data import DataLoader
from tqdm import tqdm

from cctorch import distributed as utils  # init_distributed_mode, get_rank, get_world_size
from cctorch import CCDataset, CCIterableDataset, CCModel
from cctorch.transforms import *
from cctorch.utils import write_ambient_noise_indexed


def get_args_parser(add_help=True):
    import argparse

    parser = argparse.ArgumentParser(description="Cross-Correlation using Pytorch", add_help=add_help)
    parser.add_argument(
        "--mode",
        default="CC",
        type=str,
        help="mode for tasks of CC (cross-correlation), TM (template matching), and AN (ambient noise)",
    )
    parser.add_argument("--pair_list", default=None, type=str, help="pair list")
    parser.add_argument("--data_list1", default=None, type=str, help="data list 1")
    parser.add_argument("--data_list2", default=None, type=str, help="data list 1")
    parser.add_argument("--data_path1", default="./", type=str, help="data path")
    parser.add_argument("--data_path2", default="./", type=str, help="data path")
    parser.add_argument("--data_format1", default="h5", type=str, help="data type in {h5, memmap, mseed}")
    parser.add_argument("--data_format2", default="h5", type=str, help="data type in {h5, memmap, mseed}")
    parser.add_argument("--config", default=None, type=str, help="config file")
    parser.add_argument("--result_path", default="./results", type=str, help="results path")
    parser.add_argument("--result_file", default="2024.001.h5", type=str, help="result file")
    parser.add_argument("--dataset_type", default="iterable", type=str, help="data loader type in {map, iterable}")
    parser.add_argument(
        "--block_size1", default=1024, type=int, help="Number of sample for the 1st data pair dimension"
    )
    parser.add_argument(
        "--block_size2", default=1024, type=int, help="Number of sample for the 2nd data pair dimension"
    )
    parser.add_argument("--auto_xcorr", action="store_true", help="do auto-correlation for data list")

    ## common
    parser.add_argument("--dt", default=0.01, type=float, help="time sampling interval")
    parser.add_argument("--sampling_rate", default=100, type=float, help="sampling frequency")
    parser.add_argument("--domain", default="time", type=str, help="domain in {time, freqency, stft}")
    parser.add_argument("--maxlag", default=0.5, type=float, help="maximum time lag during cross-correlation")
    parser.add_argument("--batch_size", default=1024, type=int, help="batch size")
    parser.add_argument("--buffer_size", default=10, type=int, help="buffer size for writing to h5 file")
    parser.add_argument("--workers", default=16, type=int, help="data loading workers")
    parser.add_argument("--device", default="cpu", type=str, help="device (Use cpu/cuda/mps, Default: cpu)")
    parser.add_argument("--dataset_cpu", action="store_true", help="Load data to cpu")
    parser.add_argument(
        "--dtype", default="float32", type=str, help="data type (Use float32 or float64, Default: float32)"
    )
    parser.add_argument("--normalize", action="store_true", help="normalized cross-correlation (pearson correlation)")

    ## template matching parameters
    parser.add_argument("--shift_t", action="store_true", help="shift continuous waveform to align with template time")

    ## ambient noise parameters
    parser.add_argument("--min_channel", default=0, type=int, help="minimum channel index")
    parser.add_argument("--max_channel", default=None, type=int, help="maximum channel index")
    parser.add_argument("--delta_channel", default=1, type=int, help="channel interval")
    parser.add_argument("--left_channel", default=None, type=int, help="channel index of the left end from the source")
    parser.add_argument(
        "--right_channel", default=None, type=int, help="channel index of the right end from the source"
    )
    parser.add_argument(
        "--fixed_channels",
        nargs="+",
        default=None,
        type=int,
        help="fixed channel index, if specified, min and max are ignored",
    )
    parser.add_argument("--temporal_gradient", action="store_true", help="use temporal gradient")

    # cross-correlation parameters
    parser.add_argument("--picks_csv", default="cctorch_picks.csv", type=str, help="picks file")
    parser.add_argument("--events_csv", default="cctorch_events.csv", type=str, help="events file")
    parser.add_argument("--stations_csv", default="cctorch_stations.csv", type=str, help="stations file")
    parser.add_argument("--taper", action="store_true", help="taper two data window")
    parser.add_argument("--interp", action="store_true", help="interpolate the data window along time axs")
    parser.add_argument("--scale_factor", default=10, type=int, help="interpolation scale up factor")
    parser.add_argument(
        "--channel_shift", default=0, type=int, help="channel shift of 2nd window for cross-correlation"
    )
    parser.add_argument("--reduce_t", action="store_true", help="reduce the time axis of xcor data")
    parser.add_argument(
        "--reduce_x",
        action="store_true",
        help="reduce the station axis of xcor data: only have effect when reduce_t is true",
    )
    parser.add_argument("--reduce_c", action="store_true", help="reduce the channel axis of xcor data")
    parser.add_argument(
        "--mccc", action="store_true", help="use mccc to reduce time axis: only have effect when reduce_t is true"
    )
    parser.add_argument("--phase_type1", default="P", type=str, help="Phase type of the 1st data window")
    parser.add_argument("--phase_type2", default="S", type=str, help="Phase type of the 2nd data window")
    parser.add_argument(
        "--path_xcor_data", default="", type=str, help="path to save xcor data output: path_{channel_shift}"
    )
    parser.add_argument(
        "--path_xcor_pick", default="", type=str, help="path to save xcor pick output: path_{channel_shift}"
    )
    parser.add_argument(
        "--path_xcor_matrix", default="", type=str, help="path to save xcor matrix output: path_{channel_shift}"
    )
    parser.add_argument("--path_dasinfo", default="", type=str, help="csv file with das channel info")

    # distributed training parameters
    parser.add_argument("--world-size", default=1, type=int, help="number of distributed processes")
    parser.add_argument("--dist-url", default="env://", type=str, help="url used to set up distributed training")

    # cloud
    parser.add_argument("--protocol", default="file", type=str, help="protocol")
    parser.add_argument("--token", default="application_default_credentials.json", type=str, help="token file")

    return parser


def main(args):
    logging.basicConfig(filename="cctorch.log", level=logging.INFO)
    ## let cuDNN time its algorithms for these shapes instead of guessing; the shapes are
    ## fixed for a whole run, so the one-off autotune pays for itself (measured ~6%)
    torch.backends.cudnn.benchmark = True
    utils.init_distributed_mode(args)
    rank = utils.get_rank() if args.distributed else 0
    world_size = utils.get_world_size() if args.distributed else 1

    if args.config is not None:
        with open(args.config, "r") as f:
            config = json.load(f)
        print(json.dumps(config, indent=4))
    else:
        config = None

    @dataclass
    class CCConfig:
        ## common
        mode = args.mode
        domain = args.domain
        dtype = torch.float32 if args.dtype == "float32" else torch.float64
        device = args.device
        dt = args.dt
        fs = args.sampling_rate
        if dt != 0.01:
            fs = 1 / dt
        if fs != 100:
            dt = 1 / fs
        maxlag = args.maxlag
        nlag = int(maxlag / dt)
        pre_fft = False  ## if true, do fft in dataloader
        auto_xcorr = args.auto_xcorr

        ## ambinet noise
        spectral_whitening = True
        max_channel = args.max_channel
        min_channel = args.min_channel
        delta_channel = args.delta_channel
        left_channel = args.left_channel
        right_channel = args.right_channel
        fixed_channels = args.fixed_channels
        ### preprocessing for ambient noise
        transform_on_file = True
        transform_on_batch = False
        transform_device = "cpu"
        window_size = 64
        #### bandpass filter
        fmin = 0.1
        fmax = 10
        ftype = "bandpass"
        alpha = 0.05  # tukey window parameter
        order = 2
        #### Decimate
        decimate_factor = 2

        ## cross-correlation
        nma = (20, 0)
        reduce_t = args.reduce_t
        reduce_x = args.reduce_x
        reduce_c = args.reduce_c
        channel_shift = args.channel_shift
        mccc = args.mccc
        use_pair_index = True if args.dataset_type == "map" else False
        # filtering
        min_cc = 0.4 if args.mode == "CC" else 0.5  # CC: |cc| of the multichannel correlation; TM keeps its detection floor
        max_shift = {"P": int(0.5 * fs), "S": int(0.85 * fs)}
        max_dt = {"P": 3.0, "S": 3.0 * 1.73}
        max_obs = 100
        min_obs = 8

        ## template matching
        shift_t = args.shift_t
        reduce_c = args.reduce_c
        normalize = args.normalize

        def __init__(self, config):
            if config is not None:
                for k, v in config.items():
                    setattr(self, k, v)

    ccconfig = CCConfig(config)

    ## Sanity check
    if args.mode == "TM":
        pass

    if rank == 0:
        #     if os.path.exists(args.result_path):
        #         print(f"Remove existing result path: {args.result_path}")
        #         if os.path.exists(args.result_path.rstrip("/") + "_backup"):
        #             shutil.rmtree(args.result_path.rstrip("/") + "_backup")
        #         shutil.move(args.result_path.rstrip("/"), args.result_path.rstrip("/") + "_backup")
        #     os.makedirs(args.result_path)

        if not os.path.exists(args.result_path):
            os.makedirs(args.result_path)

    preprocess = []
    if args.mode == "CC":
        # preprocess.append(Filtering(1, 15, 100, 0.1, ccconfig.dtype, args.device))
        if args.taper:
            preprocess.append(T.Lambda(taper_time))
        if args.domain == "time":
            preprocess.append(T.Lambda(normalize))
        elif args.domain == "frequency":
            preprocess.append(T.Lambda(fft_real_normalize))
        else:
            raise ValueError(f"domain {args.domain} not supported")
    elif args.mode == "TM":
        ## TODO add preprocess for template matching
        pass
    elif args.mode == "AN":
        ## TODO add preprocess for ambient noise
        # if args.temporal_gradient:  ## convert to strain rate
        #     preprocess.append(TemporalGradient(ccconfig.fs))
        # preprocess.append(TemporalMovingNormalization(int(ccconfig.maxlag * ccconfig.fs)))  # 30s for 25Hz
        # preprocess.append(
        #     Filtering(
        #         ccconfig.fmin,
        #         ccconfig.fmax,
        #         ccconfig.fs,
        #         ccconfig.ftype,
        #         ccconfig.alpha,
        #         ccconfig.dtype,
        #         ccconfig.transform_device,
        #     )
        # )  # 50Hz # not working on M1
        # # preprocess.append(Decimation(ccconfig.decimate_factor))  # 25Hz
        # preprocess.append(T.Lambda(remove_spatial_median))
        # preprocess.append(TemporalMovingNormalization(int(2 * ccconfig.fs // ccconfig.decimate_factor)))  # 2s for 25Hz
        pass

    if len(preprocess) > 0:
        preprocess = T.Compose(preprocess)
    else:
        preprocess = None

    postprocess = []
    if args.mode == "CC":
        ## TODO: add postprocess for cross-correlation
        postprocess.append(DetectPeaksCC(kernel=3, stride=1, topk=3))
    elif args.mode == "TM":
        postprocess.append(
            DetectPeaksTM(vmin=0.6, kernel=301, stride=1, nmad=getattr(ccconfig, "nmad", 0.0))
        )  # topk defaults to every peak the NMS kernel can produce in the file
    elif args.mode == "AN":
        ## TODO: add postprocess for ambient noise
        pass
    postprocess = T.Compose(postprocess)

    if args.dataset_type == "map":
        dataset = CCDataset(
            config=ccconfig,
            pair_list=args.pair_list,
            data_list1=args.data_list1,
            data_list2=args.data_list2,
            block_size1=args.block_size1,
            block_size2=args.block_size2,
            data_path1=args.data_path1,
            data_path2=args.data_path2,
            data_format1=args.data_format1,
            data_format2=args.data_format2,
            device="cpu" if args.workers > 0 else args.device,
            transforms=preprocess,
            rank=rank,
            world_size=world_size,
        )
    elif args.dataset_type == "iterable":  ## prefered
        dataset = CCIterableDataset(
            config=ccconfig,
            pair_list=args.pair_list,
            data_list1=args.data_list1,
            data_list2=args.data_list2,
            block_size1=args.block_size1,
            block_size2=args.block_size2,
            data_path1=args.data_path1,
            data_path2=args.data_path2,
            data_format1=args.data_format1,
            data_format2=args.data_format2,
            device="cpu" if args.dataset_cpu else args.device,
            transforms=preprocess,
            batch_size=args.batch_size,
            rank=rank,
            world_size=world_size,
        )
    else:
        raise ValueError(f"dataset_type {args.dataset_type} not supported")
    # if len(dataset) < world_size:
    #     raise ValueError(f"dataset size {len(dataset)} is smaller than world size {world_size}")

    if args.distributed:
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=False)
    else:
        sampler = torch.utils.data.SequentialSampler(dataset)

    dataloader = DataLoader(
        dataset,
        batch_size=None,
        # num_workers=args.workers if args.dataset_type == "map" else 0,
        num_workers=args.workers if args.dataset_cpu else 0,
        sampler=sampler if args.dataset_type == "map" else None,
        pin_memory=False,
        collate_fn=lambda x: x,
    )

    ccmodel = CCModel(
        config=ccconfig,
        batch_size=args.batch_size,  ## only useful for dataset_type == map
        # to_device=False,  ## to_device is done in dataset in default
        to_device=args.dataset_cpu,
        device=args.device,
        transforms=postprocess,
    )
    ccmodel.to(args.device)

    if args.mode in ["CC", "TM"]:
        picks = pd.read_csv(args.picks_csv)
        picks.set_index("idx_pick", inplace=True)
        events = pd.read_csv(args.events_csv)
        stations = pd.read_csv(args.stations_csv)

        result_df = []
        malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None) if sys.platform == "linux" else None  # glibc only
        origin_file = os.path.join(args.result_path, f"{ccconfig.mode}_{rank:03d}_{world_size:03d}_origin.parquet")
        n_capped = 0  # traces whose nmad*MAD exceeded the ceiling; reported after the loop
        origin, pending = None, []  # the origin file's writer, opened with the first batch's columns, and the batches not yet written
        for i, data in enumerate(tqdm(dataloader, position=rank, desc=f"{rank}/{world_size}: computing")):

            if args.mode == "CC":
                idx_eve1 = data[0]["info"]["idx_eve"]
                idx_eve2 = data[1]["info"]["idx_eve"]
                idx_sta1 = data[0]["info"]["idx_sta"]   # a pair can join two instruments of one site (HH with BH): both are written
                idx_sta2 = data[1]["info"]["idx_sta"]
            if args.mode == "TM":
                idx_mseed = data[0]["index"]
                idx_eve = data[1]["info"]["idx_eve"]
            idx_sta = data[1]["info"]["idx_sta"]
            phase_type = data[1]["info"]["phase_type"]

            result = ccmodel(data)

            if args.mode == "CC":
                cc_max = result["cc_max"]
                cc_weight = result["cc_weight"]
                cc_shift = result["cc_shift"]  ## shift of cc window
                cc_dt = result["cc_dt"]
                tt_dt = result["tt_dt"] if "tt_dt" in result else 0.0  ## travel time difference
                # cc is the peak of the multichannel correlation, signed (its sign is the relative first-motion polarity);
                # weight is positive. Anything that wants a weight (dt.cc, a cc threshold) takes the magnitude.
                ## one frame per batch, not a dict per pair
                batch_df = pd.DataFrame(
                    {
                        "idx_eve1": idx_eve1,
                        "idx_eve2": idx_eve2,
                        "idx_sta1": idx_sta1,   # the two windows' instruments, at one site
                        "idx_sta2": idx_sta2,
                        "phase_type": phase_type,
                        "tt_dt": tt_dt.astype(np.float64).reshape(-1),  # float32 from the model
                        "dt": cc_dt.reshape(-1),
                        "shift": cc_shift.reshape(-1),
                        "cc": cc_max.reshape(-1),
                        "weight": cc_weight.astype(np.float64).reshape(-1),  # float32 from the model
                        "contrast": result["cc_contrast"].astype(np.float64).reshape(-1),
                        "peak_lag": result["cc_peak_lag"].reshape(-1),
                    }
                )
                ## every pair goes to the origin file as it is computed; only the pairs that pass the filter stay in memory
                ## the lesser peaks (shift2, cc2, ...) follow the present columns, written short: 0.01 sample is the spline's grid
                peaks = {}
                for k in range(result["cc_peaks_cc"].shape[-1]):
                    peaks[f"shift{k + 2}"] = result["cc_peaks_shift"][..., k].reshape(-1).round(2)
                    peaks[f"cc{k + 2}"] = result["cc_peaks_cc"][..., k].reshape(-1).astype(np.float32)
                ## as Parquet, a row group per 256 batches: as csv, pandas spent more time turning these numbers into text than the card spent on the correlations
                pending.append(pa.Table.from_pandas(batch_df.assign(**peaks), preserve_index=False))
                if origin is None:
                    origin = pq.ParquetWriter(origin_file, pending[0].schema, compression="zstd")
                if len(pending) == 256:
                    origin.write_table(pa.concat_tables(pending)); pending = []
                result_df.append(
                    batch_df[
                        (batch_df["cc"].abs() >= ccconfig.min_cc)
                        & (batch_df["shift"].abs() <= batch_df["phase_type"].map(ccconfig.max_shift))
                        & (batch_df["dt"].abs() <= batch_df["phase_type"].map(ccconfig.max_dt))
                    ]
                )
                ## glibc keeps a batch's freed arrays once the small kept rows land among them: hand them back
                if malloc_trim is not None and i % 100 == 0:
                    malloc_trim(0)

            if args.mode == "TM":
                origin_time = result["origin_time"][:, 0, 0, :]
                phase_time = result["phase_time"][:, 0, 0, :]
                max_cc = result["max_cc"][:, 0, 0, :]
                ## Detection threshold. min_cc is the absolute floor; nmad scales a
                ## per-trace threshold off the noise level of that trace, after Shelly et
                ## al. (2007), who use 8-9 x MAD recomputed per template per day. Both are
                ## applied, as Shelly does -- MAD alone lets a very quiet trace pass
                ## almost anything. nmad = 0 disables it and leaves the old behaviour.
                ## On the noisiest traces -- single-component stations especially -- nmad *
                ## MAD can land above 1.0, which no correlation coefficient can reach, so the
                ## trace is silently unable to detect anything at all, including a waveform
                ## against itself. Cap it just under 1: such a trace still demands a
                ## near-perfect match, which is the honest reading of "its noise correlates
                ## almost as well as its signal", rather than being dropped without trace.
                nmad = getattr(ccconfig, "nmad", 0.0)
                mad_ceiling = getattr(ccconfig, "mad_ceiling", 0.99)
                mad = result["mad"][:, 0, 0, 0].cpu().numpy() if "mad" in result else None

                ## DetectPeaksTM already returns these as numpy; only mad is still a tensor
                cc = np.asarray(max_cc)  # (npair, npeak)
                if nmad > 0 and mad is not None:
                    adaptive = np.minimum(nmad * mad, mad_ceiling)
                    n_capped += int((nmad * mad > mad_ceiling).sum())
                    thresh = np.maximum(ccconfig.min_cc, adaptive)
                else:
                    thresh = np.full(cc.shape[0], ccconfig.min_cc, dtype=float)

                ## one row per peak above its own trace's threshold. Vectorised because the
                ## number of peaks scales with the length of the file: over a day it is tens
                ## of thousands per pair, and a python loop over all of them costs minutes
                ## per rank while contributing nothing but the comparison.
                keep = cc > thresh[:, None]
                ip, jp = np.nonzero(keep)
                if len(ip):
                    result_df.append(
                        pd.DataFrame(
                            {
                                "idx_mseed": np.asarray(idx_mseed)[ip],
                                "idx_eve": np.asarray(idx_eve)[ip],
                                "idx_sta": np.asarray(idx_sta)[ip],
                                "phase_type": np.asarray(phase_type)[ip],
                                "phase_time": np.asarray(phase_time)[ip, jp],
                                "origin_time": np.asarray(origin_time)[ip, jp],
                                "cc": cc[ip, jp],
                                "mad": (mad[ip] if mad is not None else np.full(len(ip), np.nan)),
                                "threshold": thresh[ip],
                            }
                        )
                    )

        if origin is not None:
            if pending:
                origin.write_table(pa.concat_tables(pending))
            origin.close()
        if n_capped > 0:
            print(f"\n[rank {rank}] {n_capped} correlation traces had nmad*MAD above the "
                  f"{getattr(ccconfig, 'mad_ceiling', 0.99)} ceiling and were capped there -- their noise "
                  f"correlates about as well as their signal, so they can only ever return a "
                  f"near-perfect match", flush=True)

        if ccconfig.mode == "CC":

            # %%
            if len(result_df) > 0:

                result_df = pd.concat(result_df, ignore_index=True)  # the origin file is already written, batch by batch

                ##### More accurate by merging all results
                # if world_size > 1:
                #     dist.barrier()

                # if rank == 0:
                #     result_df = []
                #     for i in tqdm(range(world_size), desc="Merging"):
                #         if os.path.exists(
                #             os.path.join(args.result_path, f"{ccconfig.mode}_{i:03d}_{world_size:03d}_origin.csv")
                #         ):
                #             result_df.append(
                #                 pd.read_csv(
                #                     os.path.join(args.result_path, f"{ccconfig.mode}_{i:03d}_{world_size:03d}_origin.csv")
                #                 )
                #             )
                #     result_df = pd.concat(result_df)

                ### Efficient but less accurate when event pairs split into different files
                ## (the filter on cc, shift and dt ran per batch above; cc is signed, the peak was searched on |cc|)

                # %% merge different instrument types of the same stations
                stations["network_station"] = stations["network"] + "." + stations["station"]
                result_df = result_df.merge(stations[["network_station", "idx_sta"]].rename(columns={"idx_sta": "idx_sta1"}), on="idx_sta1", how="left")   # the site of both windows
                result_df.sort_values("weight", ascending=False, inplace=True)
                result_df = (
                    result_df.groupby(["idx_eve1", "idx_eve2", "network_station", "phase_type"]).first().reset_index()
                )
                result_df.drop(columns=["network_station"], inplace=True)

                # %% filter based on cc observations
                ## the max_obs heaviest times of every event pair with at least min_obs
                result_df = result_df[result_df.groupby(["idx_eve1", "idx_eve2"])["weight"].transform("size") >= ccconfig.min_obs]
                result_df = result_df.sort_values(["idx_eve1", "idx_eve2", "weight"], ascending=[True, True, False])
                result_df = result_df.groupby(["idx_eve1", "idx_eve2"]).head(ccconfig.max_obs)

                # %%
                event_idx_dict = events["event_index"].to_dict()  ##  faster than using .loc
                station_id_dict = stations["station"].to_dict()

                # %%
                result_df.to_csv(
                    os.path.join(args.result_path, f"{ccconfig.mode}_{rank:03d}_{world_size:03d}.csv"), index=False
                )

                # %% write to cc file
                with open(
                    os.path.join(args.result_path, f"{ccconfig.mode}_{rank:03d}_{world_size:03d}_dt.cc"), "w"
                ) as fp:
                    ## result_df is in the order of its event pairs (sorted above): a header where the pair changes, then its times.
                    ## One pass over plain columns; a groupby with a pandas row per time took a minute per 50,000 pairs.
                    pair = None
                    for i, j, k, dt, weight, phase_type in zip(*(result_df[c].tolist() for c in ("idx_eve1", "idx_eve2", "idx_sta1", "dt", "weight", "phase_type"))):
                        if (i, j) != pair:
                            pair = (i, j)
                            fp.write(f"# {event_idx_dict[i]} {event_idx_dict[j]} 0.000\n")
                        fp.write(f"{station_id_dict[k]} {dt: .4f} {weight:.4f} {phase_type}\n")   # dt.cc names the site; both windows are at it

        # Leave merging to the postprocess script
        # if world_size > 1:
        #     dist.barrier()

        # if rank == 0:
        #     for rank in range(world_size):
        #         if not os.path.exists(
        #             os.path.join(args.result_path, f"{ccconfig.mode}_{rank:03d}_{world_size:03d}.csv")
        #         ):
        #             continue
        #         if rank == 0:
        #             cmd = f"cat {args.result_path}/CC_{rank:03d}_{world_size:03d}.csv > {args.result_path}/CC_{world_size:03d}.csv"
        #         else:
        #             cmd = f"tail -n +2 {args.result_path}/CC_{rank:03d}_{world_size:03d}.csv >> {args.result_path}/CC_{world_size:03d}.csv"
        #         print(cmd)
        #         os.system(cmd)

        # if rank == 0:
        #     cmd = f"cat {args.result_path}/CC_*_{world_size:03d}_dt.cc > {args.result_path}/CC_{world_size:03d}_dt.cc"
        #     print(cmd)
        #     os.system(cmd)

    if ccconfig.mode == "TM":

        if len(result_df) > 0:
            ## a list of per-batch frames now, not a list of row dicts
            result_df = pd.concat(result_df, ignore_index=True)
            result_df.to_csv(
                os.path.join(args.result_path, f"{ccconfig.mode}_{rank:03d}_{world_size:03d}.csv"), index=False
            )

        # if world_size > 1:
        #     dist.barrier()

        # if rank == 0:
        result_df = []
        for i in tqdm(range(world_size), desc="Merging"):
            if os.path.exists(os.path.join(args.result_path, f"{ccconfig.mode}_{i:03d}_{world_size:03d}.csv")):
                result_df.append(
                    pd.read_csv(os.path.join(args.result_path, f"{ccconfig.mode}_{i:03d}_{world_size:03d}.csv"))
                )
        if len(result_df) == 0:
            return None

        result_df = pd.concat(result_df)
        print(f"Number of picks: {len(result_df)}")

        result_df["origin_time"] = pd.to_datetime(result_df["origin_time"])
        t0 = result_df["origin_time"].min()
        result_df["timestamp"] = result_df["origin_time"].apply(lambda x: (x - t0).total_seconds())
        # clustering = DBSCAN(eps=2, min_samples=3).fit(result_df[["timestamp"]].values)
        clustering = DBSCAN(eps=0.2, min_samples=3).fit(
            result_df[["timestamp"]].values, sample_weight=result_df["cc"].values
        )
        print(f"Number of events (merge picks): {len(set(clustering.labels_))}")
        result_df["event_index"] = clustering.labels_
        result_df["event_time"] = result_df.groupby("event_index")["timestamp"].transform("median")
        result_df["event_time"] = result_df["event_time"].apply(lambda x: t0 + pd.Timedelta(seconds=x))

        picks_df = result_df.copy()
        events_df = result_df[["event_index", "event_time", "cc"]].copy()
        events_df = events_df.groupby("event_index").agg(
            {"event_time": "first", "cc": "median", "event_index": "count"}
        )
        events_df = events_df.rename(columns={"event_index": "num_picks"})
        events_df["event_index"] = events_df.index
        events_df = events_df[events_df["event_index"] != -1]

        events_df["timestamp"] = (events_df["event_time"] - t0).dt.total_seconds()
        clustering = DBSCAN(eps=2, min_samples=1).fit(events_df[["timestamp"]].values)
        events_df["cluster_index"] = clustering.labels_
        events_df = events_df[events_df["cluster_index"] != -1]
        print(f"Number of events (merge events): {len(events_df['cluster_index'].unique())}")
        events_df = events_df.groupby("cluster_index").agg(
            {"event_time": "first", "cc": "median", "num_picks": "sum", "event_index": lambda x: x.tolist()}
        )
        mapping = {
            idx: i for i, row in events_df.iterrows() for idx in row["event_index"]
        }  # mapping from event_index to cluster_index
        mapping[-1] = -1
        picks_df["event_index"] = picks_df["event_index"].map(mapping)
        events_df["event_index"] = events_df.index

        picks_df.sort_values(by="phase_time", inplace=True)
        events_df.sort_values(by="event_time", inplace=True)
        picks_df.to_csv(os.path.join(args.result_path, f"{ccconfig.mode}_{world_size:03d}_pick.csv"), index=False)
        events_df.to_csv(os.path.join(args.result_path, f"{ccconfig.mode}_{world_size:03d}_event.csv"), index=False)

    if args.mode == "AN":
        MAX_WORKERS = min(64, os.cpu_count() * 2)
        print(f"Writing to {args.result_path}/{args.result_file} with {MAX_WORKERS} workers")

        # Get total pairs for pre-allocation
        total_pairs = dataset.total_pairs
        print(f"Total pairs to process: {total_pairs}")

        # Initialize zarr store path
        if args.result_path.startswith("s3://") or args.result_path.startswith("gs://"):
            store_path = f"{args.result_path}/{args.result_file}"
            storage_options = {"token": args.token}
            store = zarr.storage.FsspecStore.from_url(
                store_path, read_only=False, storage_options=storage_options
            )
        else:
            store_path = os.path.join(args.result_path, args.result_file)
            storage_options = None
            store = zarr.storage.LocalStore(store_path)

        zarr_group = zarr.open_group(store, mode="w")

        # Track state for pre-allocation and indexing
        arrays_initialized = False
        current_idx = 0

        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = set()
            results = []
            cache_size = max(1, 4096 // args.batch_size)
            chunk_size = cache_size * args.batch_size
            print(f"Batch size: {args.batch_size}, Cache size: {cache_size}, Chunk size: {chunk_size}")

            for data in tqdm(dataloader, position=rank, desc=f"{args.mode}: {rank}/{world_size}"):
                result = ccmodel(data)

                # Convert tensors to numpy in main process to avoid pickling issues
                result_np = {
                    "xcorr": result["xcorr"].cpu().numpy(),
                    "info1": result["info1"],
                    "info2": result["info2"],
                    "pair_index": result.get("pair_index"),
                }
                results.append(result_np)

                if len(results) >= cache_size:
                    # Count items in this batch
                    batch_items = sum(r["xcorr"].shape[0] for r in results)

                    # Pre-allocate arrays on first batch
                    if not arrays_initialized:
                        # Get squeezed shape to match write function behavior (np.squeeze removes all size-1 dims)
                        xcorr_shape = np.squeeze(results[0]["xcorr"][0]).shape
                        zarr_group.create_dataset(
                            "xcorr",
                            shape=(total_pairs,) + xcorr_shape,
                            chunks=(chunk_size,) + xcorr_shape,
                            dtype=results[0]["xcorr"].dtype,
                        )
                        zarr_group.create_dataset(
                            "id1", shape=(total_pairs,), chunks=(chunk_size,), dtype=str
                        )
                        zarr_group.create_dataset(
                            "id2", shape=(total_pairs,), chunks=(chunk_size,), dtype=str
                        )
                        arrays_initialized = True

                    start_idx = current_idx
                    current_idx += batch_items

                    # Submit to worker - pass store path (string) and index range
                    future = executor.submit(
                        write_ambient_noise_indexed,
                        results,
                        store_path,
                        start_idx,
                        storage_options,
                    )
                    futures.add(future)
                    results = []

                    if len(futures) >= MAX_WORKERS:
                        done, futures = wait(futures, return_when=FIRST_COMPLETED)
                        for completed in done:
                            try:
                                completed.result()
                            except Exception as e:
                                logging.error(f"Error writing result: {e}")

            # Handle remaining results
            if len(results) > 0:
                batch_items = sum(r["xcorr"].shape[0] for r in results)

                if not arrays_initialized:
                    xcorr_shape = np.squeeze(results[0]["xcorr"][0]).shape
                    zarr_group.create_dataset(
                        "xcorr",
                        shape=(total_pairs,) + xcorr_shape,
                        chunks=(chunk_size,) + xcorr_shape,
                        dtype=results[0]["xcorr"].dtype,
                    )
                    zarr_group.create_dataset(
                        "id1", shape=(total_pairs,), chunks=(chunk_size,), dtype=str
                    )
                    zarr_group.create_dataset(
                        "id2", shape=(total_pairs,), chunks=(chunk_size,), dtype=str
                    )
                    arrays_initialized = True

                start_idx = current_idx
                future = executor.submit(
                    write_ambient_noise_indexed,
                    results,
                    store_path,
                    start_idx,
                    storage_options,
                )
                futures.add(future)

            # Wait for all remaining futures
            for future in futures:
                try:
                    future.result()
                except Exception as e:
                    logging.error(f"Error writing result: {e}")


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    main(args)
