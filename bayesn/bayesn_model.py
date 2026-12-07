"""
BayeSN SED Model. Defines a class which allows you to fit or simulate from the
BayeSN Optical+NIR SED model.
"""

import json
import os
import re
import subprocess
import sys
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.interpolate import interp1d
from scipy.integrate import simpson
import numpyro
from numpyro.infer import MCMC, NUTS, init_to_median, init_to_sample, init_to_value, Predictive
import numpyro.distributions as dist
from numpyro.optim import Adam
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta, AutoMultivariateNormal, AutoDiagonalNormal, AutoLaplaceApproximation
import h5py
import sncosmo
from .spline_utils import invKD_irr, spline_coeffs_irr, spline_coeffs_irr_vec
from .bayesn_io import write_snana_lcfile, read_systematics, write_systematics
from .lm_optim import run_lm_laplace_gn, compute_gn_scale_tril
import functools
from numpyro.handlers import substitute, trace
from numpyro.infer.util import log_density, _unconstrain_reparam, initialize_model, potential_energy
import pickle
import pandas as pd
import jax
from jax import device_put
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.scipy.special import ndtri, ndtr
from jax.random import PRNGKey, split
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
import astropy.constants as const
from astropy.io import ascii, fits
import matplotlib as mpl
from matplotlib import rc
import arviz
import extinction
import timeit
from astropy.io import fits
from ruamel.yaml import YAML
import time
from tqdm import tqdm
from astropy.table import QTable
from .zltn_utils import *

from collections import OrderedDict as odict

yaml = YAML(typ='safe')
yaml.default_flow_style = False

jax.config.update('jax_enable_x64', True)  # Enables 64 computation

# unvaried value of each non-training shift; keep magobs out, unflatten iterates this
SYSTEMATIC_NOMINAL = {'mwebv_scale': 1.0, 'mwebv_shift': 0.0, 'mw_rv_shift': 0.0,
                      'redshift_final_shift': 0.0}

# every name --systematic accepts; magobs is absent from SYSTEMATIC_NOMINAL and training is not a shift
SYSTEMATIC_NAMES = {'mwebv_scale', 'mwebv_shift', 'mw_rv_shift', 'redshift_final_shift',
                    'magobs_shift_zp_params', 'mag_shift', 'lam_shift', 'training'}

np.seterr(divide='ignore', invalid='ignore')  # Disable divide by zero warnings

# jax.config.update('jax_platform_name', 'cpu')  # Forces CPU


def _predict(model, args, kwargs, z_unc):
    """
    Run model at unconstrained latents z_unc and return the obs-site distribution loc
    (predicted flux), scale, observed value, and a 0/1 mask (1 for valid observations,
    0 for padded/masked). The Gauss-Newton solver builds its residuals from these.
    """
    # map the unconstrained latents z_unc into the model's constrained parameters
    sub_fn = functools.partial(_unconstrain_reparam, z_unc)
    substituted = substitute(model, substitute_fn=sub_fn)
    with trace() as tr:  # record every sample site so the obs site can be read back out
        substituted(*args, **kwargs)
    obs_site = tr['obs']
    obs_fn = obs_site['fn']
    # obs is wrapped in a MaskedDistribution when padded epochs are masked; unwrap it
    if isinstance(obs_fn, dist.MaskedDistribution):
        base = obs_fn.base_dist
        mask = obs_fn._mask.astype(base.loc.dtype)
    else:
        base = obs_fn
        mask = jnp.ones_like(base.loc)
    return base.loc, base.scale, obs_site['value'], mask


def _prior_pot(model, args, kwargs, z_unc):
    """
    Prior contribution to -log p(z) in unconstrained space, including the bijector
    log-det. Used by the Gauss-Newton solver for the prior parts of H and the gradient.
    """
    sub_fn = functools.partial(_unconstrain_reparam, z_unc)
    substituted = substitute(model, substitute_fn=sub_fn)
    # prior_only=True makes the model skip the likelihood, so log_density is the prior alone
    log_joint, _ = log_density(substituted, args, {**kwargs, 'prior_only': True}, {})
    return -log_joint


def load_training_systematics(model_dir):
    """
    Load systematics.npz from a model directory - the model's own training run reduced to what a fit
    needs. Returns a dict with training_mean, the posterior mean of the trained parameters, param_sigmas
    whose columns are one standard deviation each so that param_sigmas @ param_sigmas.T is their posterior
    covariance, a name->slice layout of training_mean, and the shift band names.
    """
    path = os.path.join(model_dir, 'systematics.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f'No systematics.npz in {model_dir} - this model does not provide training '
                                f'systematics, so they cannot be propagated')
    with np.load(path) as d:
        layout = {str(nm): (int(lo), int(hi)) for nm, (lo, hi) in zip(d['layout_names'], d['layout_bounds'])}
        return {'training_mean': d['training_mean'], 'param_sigmas': d['param_sigmas'], 'layout': layout,
                'band_shift_names': [str(nm) for nm in d['band_shift_names']]}


def make_covariance(syst_files, output=None, reference_table=None):
    """
    Construct total and per-systematic covariances from survey responses, in file order or the
    selection and order of reference_table. Writes the upper triangle (row-major, float32).
    Align shared labels and zero-fill missing ones across surveys.
    Repeated labels are matched in their order within the group; training must use the same artifact.
    """
    if not syst_files:
        raise ValueError('No systematics files for covariance')
    by_stem = {}  # one file per survey, preferring npz when both formats are supplied
    for syst_file in syst_files:
        file_stem = re.sub(r'\.syst\.(npz|text)$', '', syst_file, flags=re.IGNORECASE)
        if file_stem not in by_stem or syst_file.lower().endswith('.npz'):
            by_stem[file_stem] = syst_file
    surveys, sn_lists, column_indices, group_sizes = [], [], {}, {}
    for syst_file in by_stem.values():
        survey_rows, sn_list, labels_i = read_systematics(syst_file)
        if survey_rows.ndim != 2 or survey_rows.shape != (len(sn_list), len(labels_i)):
            raise ValueError(f'{syst_file}: delta_mu must have one row per SN and one column per label')
        if not np.isfinite(survey_rows).all():
            raise ValueError(f'{syst_file}: delta_mu contains non-finite values')
        label_counts, survey_columns = {}, []
        for label in labels_i:
            label = str(label)
            i = label_counts.get(label, 0)
            column = (label, i)  # keep repeated training axes distinct
            label_counts[label] = i + 1
            if column not in column_indices:
                column_indices[column] = len(column_indices)
            survey_columns.append(column_indices[column])
        for label, count in label_counts.items():
            if label in group_sizes and count != group_sizes[label]:
                raise ValueError(f'{syst_file}: {label} has {count} axes, expected {group_sizes[label]}; '
                                 f'shared systematics must have the same axes in every file')
            group_sizes[label] = count
        surveys.append((survey_rows, survey_columns))
        sn_lists.append(sn_list)

    delta_mu = np.zeros((sum(rows.shape[0] for rows, _ in surveys), len(column_indices)))
    start = 0
    for rows, survey_columns in surveys:
        stop = start + rows.shape[0]
        delta_mu[start:stop, survey_columns] = rows
        start = stop
    labels = np.array([label for label, _ in column_indices], dtype=str)
    sn_list = np.concatenate(sn_lists).astype(str)
    if reference_table is not None:
        with open(reference_table) as f:
            for header_row, line in enumerate(f):
                words = line.split()
                if words and words[0] in ('VARNAMES:', 'CID', 'SNID'):
                    break
            else:
                raise ValueError(f'{reference_table}: no CID or SNID table header')
        table = pd.read_csv(reference_table, skiprows=header_row, comment='#', sep=r'\s+',
                            dtype=str, keep_default_na=False)
        cid_column = next((key for key in ('CID', 'SNID') if key in table), None)
        if cid_column is None or table.empty:
            raise ValueError(f'{reference_table}: no SN rows with a CID or SNID column')
        cids = table[cid_column].to_numpy()
        if len(set(cids)) != len(cids):
            raise ValueError(f'{reference_table}: duplicate CIDs make row matching ambiguous')
        if len(set(sn_list)) != len(sn_list):
            raise ValueError('Response tables contain duplicate CIDs; reference matching is ambiguous')
        row_indices = {cid: i for i, cid in enumerate(sn_list)}
        missing = [cid for cid in cids if cid not in row_indices]
        if missing:
            raise ValueError(f'{reference_table}: {len(missing)} CIDs have no systematic response: {missing[:5]}')
        delta_mu = delta_mu[[row_indices[cid] for cid in cids]]

    formats = {'npz' if f.lower().endswith('.npz') else 'txt' for f in syst_files}

    def write(cov, path):  # the same arrays either way: the number of SNe, then the upper triangle
        cov_triu = cov[np.triu_indices_from(cov)].astype(np.float32)
        if 'npz' in formats:
            np.savez(path, nsn=[cov.shape[0]], cov=cov_triu, allow_pickle=False)
        if 'txt' in formats:
            with open(f'{path}.TEXT', 'w') as f:
                f.write(f'{cov.shape[0]}\n')
                f.write('\n'.join(f'{v:.10e}' for v in cov_triu) + '\n')

    # named after the first file, beside it: {version}_{fitopt}_COVSYS.npz, split or not
    cov_file = output or re.sub(r'(_SPLIT\d+)?\.syst\.(npz|text)$', '', syst_files[0],
                                flags=re.IGNORECASE) + '_COVSYS'
    write(delta_mu @ delta_mu.T, cov_file)
    written = ', '.join('npz' if fmt == 'npz' else 'TEXT' for fmt in sorted(formats))
    print(f'Constructed covariance for {delta_mu.shape[0]} SNe in '
          f'{os.path.basename(cov_file)} ({written})')
    for label in dict.fromkeys(str(l) for l in labels):  # one file per systematic, contributions are additive
        cols = delta_mu[:, labels == label]
        write(cols @ cols.T, f'{cov_file}_{label}')
        print(f'  {label:20s} {cols.shape[1]:5d} columns -> {os.path.basename(cov_file)}_{label} ({written})')


class SEDmodel(object):
    """
    BayeSN-SED Model

    Class which imports a BayeSN model, and allows one to fit or simulate
    Type Ia supernovae based on this model.

    Parameters
    ----------
    num_devices: int, optional
            If running on a CPU, numpyro will by default see it as a single device - this argument will set the number
            of available cores for numpyro to use e.g. set to 4, you can train 4 chains on 4 cores in parallel. Defaults
            to 4.
    load_model : str, optional
        Can be either a pre-defined BayeSN model name (see table below), or
        a path to directory containing a set of .txt files from which a
        valid model can be constructed. Currently implemented default models
        are listed below - default is T21.

        ``G26_model``: Grayling+26 BayeSN model (arXiv:2606.19429).
                        Covers rest wavelength range of 2800-10800A (ugriz). Intended for cosmology; jointly fits
                        filter wavelength and zero-point cross-calibration shifts alongside the SED, using Dovekie
                        as an informative prior. Population RV distribution. Trained on 1024 SNe Ia from the
                        Kenworthy+21 compilation with Dovekie calibration updates (Foundation, CfA3, CfA4, CSP,
                        SDSS, PS1, DES, SNLS).
        ``G25_model``: Grayling+26 phase-extended optical+NIR BayeSN model (MNRAS 548, stag340; arXiv:2510.11719;
                        BayeSN-TD). Covers rest wavelength range of 2800-18500A (UBgVrizYJH) and phase range
                        -10 to +85 days, motivated by fitting late-time observations of strongly-lensed SNe Ia.
                        Population RV distribution. Trained on 278 SNe Ia combining Avelino+19 low-z compilation,
                        Foundation DR1 (Foley+18, Jones+19), and CSP-I.
        ``W22_model``: Ward+22 No-Split BayeSN model (ApJ 956, 111; arXiv:2209.10558).
                        Covers rest wavelength range of 3000-18500A (BVRIYJH). No treatment of host mass effects.
                        Global RV assumed. Trained on Foundation DR1 (Foley+18, Jones+19) and low-z Avelino+19
                        (ApJ, 887, 106) compilation of CfA, CSP and others.
        ``T21_model``: Thorp+21 No-Split BayeSN model (arXiv:2102:05678).
                        Covers rest wavelength range of 3500-9500A (griz). No treatment of host mass effects.
                        Global RV assumed. Trained on Foundation DR1 (Foley+18, Jones+19).
        ``M20_model``: Mandel+20 BayeSN model (arXiv:2008.07538).
                        Covers rest wavelength range of 3000-18500A (BVRIYJH). No treatment of host mass effects.
                        Global RV assumed. Trained on low-z Avelino+19 (ApJ, 887, 106) compilation of CfA, CSP and
                        others.
    fiducial_cosmology :  dict, optional
        Dictionary containg kwargs ``{H0, Om0}`` for initialising an ``astropy.cosmology.FlatLambdaCDM`` instance.
        Defaults to Riess+16 (ApJ, 826, 56) cosmology:
        ``{H0:73.24, "Om0":0.28}``.
    filter_yaml: str, optional
        Path to yaml file containing details on filters and standards to use. If not specified, will look for a file
        called filters.yaml in directory that BayeSN is called from.

    Methods
    -------

    dust_model:
        Defines numpyro model for inferring dust parameters with population level SN parameters fixed based on
        previously trained model.
    dust_redshift_model:
        Defines numpyro model for inferring dust parameters with population level SN parameters fixed based on
        previously trained model, allowing the means of the RV and AV distribution to linearly evolve with redshift
    dust_model_split_mag:
        Defines numpyro model for inferring dust parameters, splitting the population in two based on host galaxy
        stellar mass as well as allowing an intrinsic magnitude offset between the bins. Population level SN parameters
        are fixed based on previously trained model.
    dust_model_split_sed:
        Defines numpyro model for inferring dust parameters, splitting the population in two based on host galaxy
        stellar mass as well as allowing an intrinsic SED difference between the bins. Population level SN parameters
        are fixed based on previously trained model.
    fit_model_globalRV:
        Defines numpyro model for fitting latent SN parameters including distance, conditioned on fixed population
        level parameters based on previously trained model. Assumes single global RV across population.
    fit_model_popRV:
        Defines numpyro model for fitting latent SN parameters including distance, conditioned on fixed population
        level parameters based on previously trained model. Assumes truncated Gaussian population RV distribution.
    get_flux_batch:
        Get integrated fluxes for BayeSN SED model across a large number of SNe, phases and bands.
    def get_flux_from_chains:
        Get model photometry from BayeSN SED model for posterior samples from model fitting chains.
    get_mag_batch:
        Get magnitudes for BayeSN SED model across a large number of SNe, phases and bands.
    get_spectra:
        Get spectra for BayeSN SED model across a large number of SNe and phases.
    initial_guess:
        Defined method used to initialise chains for model training.
    parse_yaml_input:
        Parse the input yaml file along with any command line arguments to define the job being run.
    postprocess:
        Postprocess the output of the MCMC run if required and save the chains and summaries.
    process_dataset:
        Process a set of data for use by the BayeSN model.
    run:
        Run an inference job using the BayeSN model.
    sample_AV:
        Sample AV from the population distribution based on a pre-trained model.
    sample_del_M:
        Sample delta_M from the population distribution based on a pre-trained model.
    sample_epsilon:
        Sample epsilon from the population distribution based on a pre-trained model.
    sample_theta:
        Sample theta from the population distribution based on a pre-trained model.
    simulate_light_curve:
        Simulate a light curve or set of light curves from the BayeSN SED model.
    simulate_spectrum:
        Simulate a specrum or set of spectra from the BayeSN SED model.
    spline_coeffs_irr_step:
        Vectorized version of spline coefficient calculations in spline_utils.
    train_model_globalRV:
        Defines numpyro model to train the BayeSN SED model assuming a truncated Gaussian RV population distribution.
    train_model_popRV:
        Defines numpyro model to train the BayeSN SED model assuming a single global fixed RV value across the
        population.

    Attributes
    ----------
    cosmo: `astropy.cosmology.FlatLambdaCDM`
        Defines the fiducial cosmology assumed by the model when training
    RV_MW: float
        RV value for calculating Milky Way extinction
    sigma_pec: float
        Peculiar velocity to be used in calculating redshift uncertainties, set to 150 km/s
    l_knots: array-like
        Array of wavelength knots which the model is defined at
    t_knots: array-like
        Array of time knots which the model is defined at
    W0: array-like
        W0 matrix for loaded model
    W1: array-like
        W1 matrix for loaded model
    L_Sigma: array-like
        Covariance matrix describing epsilon distribution for loaded model
    M0: float
        Reference absolute magnitude for scaling Hsiao template
    sigma0: float
        Standard deviation of grey offset parameter for loaded model
    RV: float
        Global host extinction value for loaded model
    tauA: float
        Global tauA value for exponential AV prior for loaded model
    spectrum_bins: int
        Number of wavelength bins used for modelling spectra and calculating photometry. Based on ParSNiP as presented
        in Boone+21
    hsiao_flux: array-like
        Grid of flux value for Hsiao template
    hsiao_t: array-like
        Time values corresponding to Hsiao template grid
    hsiao_l: array-like
        Wavelength values corresponding to Hsiao template grid

    Returns
    -------
    out: `bayesn_model.SEDmodel` instance
    """

    def __init__(self, num_devices=4, load_model='T21_model', filter_yaml=None, magobs_shift_zp_params = None,
                 fiducial_cosmology={"H0": 73.24, "Om0": 0.28}, fluxcal_zpt=27.5):
        # Settings for jax/numpyro
        numpyro.set_host_device_count(num_devices)
        self.start_time = time.time()
        self.end_time = None
        # os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
        print('Current devices:', jax.devices())

        self.__root_dir__ = os.path.dirname(os.path.abspath(__file__))
        print(f'Currently working in {os.getcwd()}')

        # Load built-in filter_yaml and add custom filters if specified
        self.cosmo = FlatLambdaCDM(**fiducial_cosmology)
        self.data = None
        self.hsiao_interp = None
        self._lam_shift = None  # fit-ordered per-band shifts applied when systematics propagation is on (else inert)
        self._mag_shift = None
        self._syst = None  # loaded training-posterior systematics (set only when systematics is enabled)
        self.RV_MW = device_put(jnp.array(3.1))
        self.sigma_pec = device_put(jnp.array(150 / 3e5))
        self.sn_list = None
        self.filter_yaml = filter_yaml
        built_in_models = next(os.walk(os.path.join(self.__root_dir__, 'model_files')))[1]

        if os.path.exists(load_model):
            print(f'Loading custom model at {load_model}')
            self.model_dir = os.path.dirname(os.path.abspath(load_model))
            with open(load_model, 'r') as file:
                params = yaml.load(file)
        elif load_model in built_in_models:
            print(f'Loading built-in model {load_model}')
            self.model_dir = os.path.join(self.__root_dir__, 'model_files', load_model)
            with open(os.path.join(self.model_dir, 'BAYESN.YAML'), 'r') as file:
                params = yaml.load(file)
        else:
            raise FileNotFoundError(f'Specified model {load_model} does not exist and does not correspond to one '
                                    f'of the built-in model {built_in_models}')

        # Define example light curve for jupyter notebook demos
        self.example_lc = os.path.join(self.__root_dir__, 'data', 'example_lcs', 'Foundation_DR1_2016W.txt')

        self.l_knots = jnp.array(params['L_KNOTS'])
        self.tau_knots = jnp.array(params['TAU_KNOTS'])
        self.W0 = jnp.array(params['W0'])
        self.W1 = jnp.array(params['W1'])
        self.L_Sigma = jnp.array(params['L_SIGMA_EPSILON'])
        self.M0 = jnp.array(params['M0'])
        self.sigma0 = jnp.array(params['SIGMA0'])
        self.tauA = jnp.array(params['TAUA'])
        if 'RV' in params.keys():
            self.model_type = 'fixed_RV'
            self.RV = jnp.array(params['RV'])
        elif 'MUR' in params.keys():
            self.model_type = 'pop_RV'
            self.mu_R = jnp.array(params['MUR'])
            self.sigma_R = jnp.array(params['SIGMAR'])

        self.trunc_val = 1.2

        self.used_band_inds = None
        self.band_weights = None
        self.ZPT = fluxcal_zpt  # FLUXCAL zeropoint default; a file's ZP_FLUXCAL overrides it when present
        self.magobs_shift_zp_params = magobs_shift_zp_params
        self._setup_band_weights()

        self.J_t_map = jax.jit(jax.vmap(self.spline_coeffs_irr_step, in_axes=(0, None, None)))

    def _load_hsiao_template(self):
        """
        Loads the Hsiao template from the internal HDF5 file.

        Stores the template as an attribute of `SEDmodel`.


        Returns
        -------

        """
        with h5py.File(os.path.join(self.__root_dir__, 'data', 'hsiao.h5'), 'r') as file:
            data = file['default']

            hsiao_phase = data['phase'][()].astype('float64')
            hsiao_wave = data['wave'][()].astype('float64')
            hsiao_flux = data['flux'][()].astype('float64')

        KD_l_hsiao = invKD_irr(hsiao_wave)
        self.KD_t_hsiao = device_put(invKD_irr(hsiao_phase))
        self.J_l_T_hsiao = device_put(spline_coeffs_irr(self.model_wave, hsiao_wave, KD_l_hsiao))

        self.hsiao_t = device_put(hsiao_phase)
        self.hsiao_l = device_put(hsiao_wave)
        self.hsiao_flux = device_put(hsiao_flux.T)
        self.hsiao_flux = jnp.matmul(self.J_l_T_hsiao, self.hsiao_flux)

    def _setup_band_weights(self, mag_shifts=None, lam_shifts=None):
        """
        Sets up the interpolation for the band weights used for photometry as well as calculating the zero points for
        each band. This code is partly based off ParSNiP from Boone+21
        """
        # Build the model in log wavelength
        self.min_wave = self.l_knots[0]
        self.max_wave = self.l_knots[-1]
        self.spectrum_bins = 300
        self.band_oversampling = 51
        self.max_redshift = 4

        model_log_wave = np.linspace(np.log10(self.min_wave),
                                     np.log10(self.max_wave),
                                     self.spectrum_bins)

        model_spacing = model_log_wave[1] - model_log_wave[0]

        band_spacing = model_spacing / self.band_oversampling
        band_max_log_wave = (
                np.log10(self.max_wave * (1 + self.max_redshift))
                + band_spacing
        )

        # Oversampling must be odd.
        assert self.band_oversampling % 2 == 1
        pad = (self.band_oversampling - 1) // 2
        band_log_wave = np.arange(np.log10(self.min_wave),
                                  band_max_log_wave, band_spacing)
        band_wave = 10 ** band_log_wave

        # Load in-built filter yaml first
        with open(os.path.join(self.__root_dir__, 'bayesn-filters', 'filters.yaml'), 'r') as file:
            filter_dict = yaml.load(file)

        # Prepend root locations for in-built filters
        for key, val in filter_dict['standards'].items():
            filter_dict['standards'][key]['path'] = os.path.join(self.__root_dir__, 'bayesn-filters', val['path'])

        for key, val in filter_dict['filters'].items():
            filter_dict['filters'][key]['path'] = os.path.join(self.__root_dir__, 'bayesn-filters', val['path'])

        # Add custom filters, if specified
        if self.filter_yaml is not None:
            if not os.path.exists(self.filter_yaml):
                raise FileNotFoundError(f'Specified filter yaml {self.filter_yaml} does not exist')
            with open(self.filter_yaml, 'r') as file:
                custom_filter_dict = yaml.load(file)
            # Add custom standards if specified---------------------
            if 'standards' in custom_filter_dict.keys():
                if 'standards_root' in custom_filter_dict.keys():
                    standards_root = custom_filter_dict['standards_root']
                else:
                    standards_root = ''
                for key, val in custom_filter_dict['standards'].items():
                    path = os.path.join(standards_root, val['path'])
                    # Fill environment variables if used e.g. $SNDATA_ROOT
                    split_path = os.path.normpath(path).split(os.path.sep)
                    root = split_path[0]
                    if root[:1] == '$':
                        env = os.getenv(root[1:])
                        if env is None:
                            raise FileNotFoundError(f'The environment variable {root} was not found')
                        path = os.path.join(env, *split_path[1:])
                    elif not os.path.isabs(path):  # If relative path, prepend yaml location
                        path = os.path.join(os.path.split(os.path.abspath(self.filter_yaml))[0], path)
                    custom_filter_dict['standards'][key]['path'] = path
                    # Add custom standard and overwrite existing one of same name if present
                    filter_dict['standards'][key] = custom_filter_dict['standards'][key]
            # Add custom filters
            if 'filters_root' in custom_filter_dict.keys():
                filters_root = custom_filter_dict['filters_root']
            else:
                filters_root = ''
            for key, val in custom_filter_dict['filters'].items():
                path = os.path.join(filters_root, val['path'])
                # Fill environment variables if used e.g. $SNDATA_ROOT
                split_path = os.path.normpath(path).split(os.path.sep)
                root = split_path[0]
                if root[:1] == '$':
                    env = os.getenv(root[1:])
                    if env is None:
                        raise FileNotFoundError(f'The environment variable {root} was not found')
                    path = os.path.join(env, *split_path[1:])
                elif not os.path.isabs(path):  # If relative path, prepend yaml location
                    path = os.path.join(os.path.split(os.path.abspath(self.filter_yaml))[0], path)
                custom_filter_dict['filters'][key]['path'] = path
                # Add custom filter and overwrite existing one of same name if present
                filter_dict['filters'][key] = custom_filter_dict['filters'][key]

        # Load standard spectra if necessary, AB is just calculated analytically so no standard spectrum is required----
        for key, val in filter_dict['standards'].items():
            path = val['path']
            if '.fits' in path:  # If fits file
                with fits.open(path) as hdu:
                    standard_df = pd.DataFrame.from_records(hdu[1].data)
                standard_lam, standard_f = standard_df.WAVELENGTH.values, standard_df.FLUX.values
            else:
                standard_txt = np.loadtxt(path)
                standard_lam, standard_f = standard_txt[:, 0], standard_txt[:, 1]
            filter_dict['standards'][key]['lam'] = standard_lam
            filter_dict['standards'][key]['f_lam'] = standard_f

        def ab_standard_flam(l):  # Can just use analytic function for AB spectrum
            f = (const.c.to('AA/s').value / 1e23) * (l ** -2) * 10 ** (-48.6 / 2.5) * 1e23
            return f

        # Load filters------------------------------
        band_weights, band_weights_shift, zps, offsets, zp_moments = [], [], [], [], []
        self.band_dict, self.zp_dict, self.band_lim_dict = {}, {}, {}

        # Prepare NULL band. This is a fake band with a very wide wavelength range used only for padded data points to
        # ensure that these padded data points never fall out of the wavelength coverage of the model. These padded
        # data points do not contribute to the likelihood in any way, this is entirely for computational reasons
        self.band_dict['NULL_BAND'] = 0
        self.zp_dict['NULL_BAND'] = 10  # Arbitrary number
        self.band_lim_dict['NULL_BAND'] = band_wave[0], band_wave[-1]
        band_weights.append(np.ones_like(band_wave))
        band_weights_shift.append(np.ones_like(band_wave))
        zps.append(10)
        offsets.append(0)
        zp_moments.append([0., 0.])  # NULL band carries no real filter, so no zeropoint shift

        band_ind = 1
        for key, val in filter_dict['filters'].items():
            band, magsys, offset = key, val['magsys'], val['magzero']
            try:
                R = np.loadtxt(val['path'])
            except:
                raise FileNotFoundError(f'Filter response file {val["path"]} not found for {key}')

            # Convert wavelength units if required, model is defined in Angstroms
            units = val.get('lam_unit', 'AA')
            if units.lower() == 'nm':  # Convert from nanometres to Angstroms
                R[:, 0] = R[:, 0] * 10
            elif units.lower() == 'micron':  # Convert from microns to Angstroms
                R[:, 0] = R[:, 0] * 1e4

            band_lam = R[:, 0] if lam_shifts is None else R[:, 0] + lam_shifts.get(band, 0.)
            if mag_shifts is not None:
                offset += mag_shifts.get(band, 0.)
            in_band = band_lam[R[:, 1] > 0.01 * R[:, 1].max()]
            band_low_lim, band_up_lim = in_band[0], in_band[-1]

            # Convolve the bands to match the sampling of the spectrum.
            band_conv_transmission = np.interp(band_wave, band_lam, R[:, 1], left=0, right=0)

            dlamba = np.diff(band_wave)
            dlamba = np.concatenate([dlamba, dlamba[-1:]])

            num = band_wave * band_conv_transmission * dlamba
            denom = num.sum()
            band_weight = num / denom

            band_weights.append(band_weight)
            band_weights_shift.append(band_conv_transmission)  # raw transmission for the wavelength-shift path

            # Get zero points
            lam = R[:, 0]
            # Call magobs_shift_zp_params here
            def shift_standard(magobs_shift_zp_params, lam):
                a, b, c = magobs_shift_zp_params
                lam_micron = lam / 1e4 #SNANA expects the polynomial in microns.
                dm = a + b * lam_micron + c * lam_micron**2
                return 10**(-0.4 * dm) #Converting to fractional space for your health.

            if self.magobs_shift_zp_params is not None:
                shift_spec = shift_standard(self.magobs_shift_zp_params, lam)
            else:
                shift_spec = 1

            # Get zero points
            if magsys == 'ab':
                zp = ab_standard_flam(lam)*shift_spec
            else:
                standard = filter_dict['standards'][magsys]
                zp = interp1d(standard['lam'], standard['f_lam'], kind='cubic')(lam)*shift_spec

            int1 = simpson(lam * zp * R[:, 1], x=lam)
            int2 = simpson(lam * R[:, 1], x=lam)
            lam_micron = lam / 1e4  # SNANA's magobs polynomial is in microns
            zp_moments.append([simpson(lam * zp * R[:, 1] * lam_micron, x=lam) / int1,
                               simpson(lam * zp * R[:, 1] * lam_micron ** 2, x=lam) / int1])
            zp = 2.5 * np.log10(int1 / int2)
            self.band_dict[band] = band_ind
            self.band_lim_dict[band] = [band_low_lim, band_up_lim]
            self.zp_dict[band] = zp
            zps.append(zp)
            offsets.append(offset)
            band_ind += 1

        self.used_band_inds = np.array(list(self.band_dict.values()))
        self.zps = jnp.array(zps)
        self.offsets = jnp.array(offsets)
        self.zp_moments = jnp.array(zp_moments)  # <lam_micron>, <lam_micron^2> per band
        self.inv_band_dict = {val: key for key, val in self.band_dict.items()}

        # Get the locations that should be sampled at redshift 0. We can scale these to
        # get the locations at any redshift.
        band_interpolate_locations = jnp.arange(
            0,
            self.spectrum_bins * self.band_oversampling,
            self.band_oversampling
        )

        # Save the variables that we need to do interpolation.
        self.band_interpolate_locations = device_put(band_interpolate_locations)
        self.band_interpolate_spacing = band_spacing
        self.band_interpolate_weights = jnp.array(band_weights)
        self.band_interpolate_weights_shift = jnp.array(band_weights_shift)
        self.model_wave = 10 ** model_log_wave
        self.dlambda = jnp.diff(self.model_wave)  # model-grid spacing for the wavelength-shift path
        self.used_band_dict = {val: val for val in self.band_dict.values()}

        self.uv_ind1 = self.model_wave < 2700  # Need to use separate UV term for F99 law below 2700AA
        self.uv_ind2 = (self.model_wave < 2700) & ((1e4 / self.model_wave) >= 5.9)
        self.uv_ind3 = ((1e4 / self.model_wave[self.uv_ind1]) >= 5.9)
        self.uv_x = 1e4 / self.model_wave[self.uv_ind1]

        KD_l = invKD_irr(self.l_knots)
        self.J_l_T = device_put(spline_coeffs_irr(self.model_wave, self.l_knots, KD_l))
        self.KD_t = device_put(invKD_irr(self.tau_knots))
        self._load_hsiao_template()
        self.sim = False  # Keep track of whether data is simulated

        self.J_l_T = device_put(self.J_l_T)
        self.hsiao_flux = device_put(self.hsiao_flux)
        self.J_l_T_hsiao = device_put(self.J_l_T_hsiao)
        self.xk = jnp.array(
            [0.0, 1e4 / 26500., 1e4 / 12200., 1e4 / 6000., 1e4 / 5470., 1e4 / 4670., 1e4 / 4110., 1e4 / 2700.,
             1e4 / 2600.])
        KD_x = invKD_irr(self.xk)
        self.M_fitz_block = device_put(spline_coeffs_irr(1e4 / self.model_wave, self.xk, KD_x))

    def _calculate_band_weights(self, redshifts, ebv):
        """
        Calculates the observer-frame band weights, including the effect of Milky Way extinction, for each SN

        Parameters
        ----------
        redshifts: array-like
            Array of redshifts for each SN
        ebv: array-like
            Array of Milky Way E(B-V) values for each SN

        Returns
        -------

        weights: array-like
            Array containing observer-frame band weights

        """
        redshifts = np.asarray(redshifts)
        ebv = np.asarray(ebv)
        band_interp_locs = np.asarray(self.band_interpolate_locations)
        model_wave = np.asarray(self.model_wave)

        # Figure out the locations to sample at for each redshift.
        locs = band_interp_locs + np.log10(1 + redshifts)[:, None] / self.band_interpolate_spacing

        flat_locs = locs.flatten()

        # Linear interpolation
        int_locs = flat_locs.astype(np.int32)
        remainders = flat_locs - int_locs

        biw = np.asarray(self.band_interpolate_weights)[np.asarray(self.used_band_inds), ...]
        start = biw[..., int_locs]
        end = biw[..., int_locs + 1]

        flat_result = remainders * end + (1 - remainders) * start
        weights = flat_result.reshape((-1,) + locs.shape).transpose(1, 2, 0)
        # Normalise so max transmission = 1
        weights /= np.sum(weights, axis=1)[:, None, :]

        # Apply MW extinction
        all_lam = (model_wave[None, :] * (1 + redshifts[:, None])).flatten(order='F')
        mw_ext = (extinction.fitzpatrick99(all_lam, 1, self.RV_MW).reshape(
            (weights.shape[0], weights.shape[1]), order='F') * self.RV_MW * ebv[:, None])
        mw_ext = np.power(10, -0.4 * mw_ext)
        self.mw_ext = mw_ext  # retained for the wavelength-shift path (get_flux_batch)
        self.mw_ebv = ebv  # retained so a systematic shift in E(B-V) can be applied inside the fit

        weights = weights * mw_ext[..., None]

        # We need an extra term of 1 + z from the filter contraction.
        weights /= (1 + redshifts)[:, None, None]

        # raw-transmission weights on the per-SN grid for the shift path (mw_ext and 1+z applied later in get_flux_batch)
        biw_shift = np.asarray(self.band_interpolate_weights_shift)[np.asarray(self.used_band_inds), ...]
        flat_shift = remainders * biw_shift[..., int_locs + 1] + (1 - remainders) * biw_shift[..., int_locs]
        self.band_weights_shift = flat_shift.reshape((-1,) + locs.shape).transpose(1, 2, 0)

        return weights

    def get_spectra(self, theta, AV, W0, W1, eps, RV, J_t, hsiao_interp):
        """
        Calculates rest-frame spectra for given parameter values

        Parameters
        ----------
        theta: array-like
            Set of theta values for each SN
        AV: array-like
            Set of host extinction values for each SN
        W0: array-like
            Global W0 matrix
        W1: array-like
            Global W1 matrix
        eps: array-like
            Set of epsilon values for each SN, describing residual colour variation
        RV: float
            Global R_V value for host extinction (need to allow this to be variable in future)
        J_t: array-like
            Matrix for cubic spline interpolation in time axis for each SN
        hsiao_interp: array-like
            Array containing Hsiao template spectra for each t value, comprising model for previous day, next day and
            t % 1 to allow for linear interpolation


        Returns
        -------

        model_spectra: array-like
            Matrix containing model spectra for all SNe at all time-steps

        """
        num_batch = theta.shape[0]
        # W0 = jnp.repeat(W0[None, ...], num_batch, axis=0)
        # W1 = jnp.repeat(W1[None, ...], num_batch, axis=0)

        W = W0 + theta[..., None, None] * W1 + eps

        WJt = jnp.matmul(W, J_t)
        W_grid = jnp.matmul(self.J_l_T, WJt)

        low_hsiao = self.hsiao_flux[:, hsiao_interp[0, ...].astype(int)]
        up_hsiao = self.hsiao_flux[:, hsiao_interp[1, ...].astype(int)]
        H_grid = ((1 - hsiao_interp[2, :]) * low_hsiao + hsiao_interp[2, :] * up_hsiao).transpose(2, 0, 1)

        model_spectra = H_grid * 10 ** (-0.4 * W_grid)

        # Extinction----------------------------------------------------------
        f99_x0 = 4.596
        f99_gamma = 0.99
        f99_c2 = -0.824 + 4.717 / RV
        f99_c1 = 2.030 - 3.007 * f99_c2
        f99_c3 = 3.23
        f99_c4 = 0.41
        f99_c5 = 5.9
        f99_d1 = self.xk[7] ** 2 / ((self.xk[7] ** 2 - f99_x0 ** 2) ** 2 + (f99_gamma * self.xk[7]) ** 2)
        f99_d2 = self.xk[8] ** 2 / ((self.xk[8] ** 2 - f99_x0 ** 2) ** 2 + (f99_gamma * self.xk[8]) ** 2)
        yk = jnp.zeros((num_batch, 9))
        yk = yk.at[:, 0].set(-RV)
        yk = yk.at[:, 1].set(0.26469 * RV / 3.1 - RV)
        yk = yk.at[:, 2].set(0.82925 * RV / 3.1 - RV)
        yk = yk.at[:, 3].set(-0.422809 + 1.00270 * RV + 2.13572e-4 * RV ** 2 - RV)
        yk = yk.at[:, 4].set(-5.13540e-2 + 1.00216 * RV - 7.35778e-5 * RV ** 2 - RV)
        yk = yk.at[:, 5].set(0.700127 + 1.00184 * RV - 3.32598e-5 * RV ** 2 - RV)
        yk = yk.at[:, 6].set(
            1.19456 + 1.01707 * RV - 5.46959e-3 * RV ** 2 + 7.97809e-4 * RV ** 3 - 4.45636e-5 * RV ** 4 - RV)
        yk = yk.at[:, 7].set(f99_c1 + f99_c2 * self.xk[7] + f99_c3 * f99_d1)
        yk = yk.at[:, 8].set(f99_c1 + f99_c2 * self.xk[8] + f99_c3 * f99_d2)

        A = AV[..., None] * (1 + (self.M_fitz_block @ yk.T).T / RV[..., None])

        c2 = -0.824 + 4.717 / RV[..., None]
        c1 = 2.030 - 3.007 * c2
        x2 = self.uv_x * self.uv_x
        y = x2 - f99_x0 * f99_x0
        d = x2 / (y * y + x2 * f99_gamma * f99_gamma)
        k = c1 + c2 * self.uv_x + f99_c3 * d

        A = A.at[:, self.uv_ind1].set(AV[..., None] * (1. + k / RV[..., None]))
        y = self.uv_x - f99_c5
        y2 = y * y
        k += f99_c4 * (0.5392 * y2 + 0.05644 * y2 * y)
        A = A.at[:, self.uv_ind2].set(AV[..., None] * (1. + k[..., self.uv_ind3] / RV[..., None]))

        f_A = 10 ** (-0.4 * A)
        model_spectra = model_spectra * f_A[..., None]

        return model_spectra

    def get_flux_batch(self, M0, theta, AV, W0, W1, eps, Ds, RV, band_indices, mask, J_t, hsiao_interp, weights,
                       z=None, lam_shift=None, mag_shift=None, mw_ext=None, z_shift=0.0):
        """
        Calculates observer-frame fluxes for given parameter values

        Parameters
        ----------
        M0: float or array-like
            Normalising constant to scale Hsiao template to correct order of magnitude. Typically fixed to -19.5
            although can be inferred separately for different bins in a mass split analysis
        theta: array-like
            Set of theta values for each SN
        AV: array-like
            Set of host extinction values for each SN
        W0: array-like
            Global W0 matrix
        W1: array-like
            Global W1 matrix
        eps: array-like
            Set of epsilon values for each SN, describing residual colour variation
        Ds: array-like
            Set of distance moduli for each SN
        RV: float
            Global R_V value for host extinction (need to allow this to be variable in future)
        band_indices: array-like
            Array containing indices describing which filter each observation is in
        mask: array-like
            Array containing mask describing whether observations should contribute to the posterior
        J_t: array-like
            Matrix for cubic spline interpolation in time axis for each SN
        hsiao_interp: array-like
            Array containing Hsiao template spectra for each t value, comprising model for previous day, next day and
            t % 1 to allow for linear interpolation
        weights: array_like
            Array containing band weights to use for photometry
        z: array-like, optional
            Per-SN redshifts, required when lam_shift is given (shifts are applied rest-frame)
        lam_shift: array-like, optional
            Per-band observer-frame wavelength shifts; None (default) applies no shift
        mag_shift: array-like, optional
            Per-band magnitude/zeropoint shifts; None (default) applies no shift

        Returns
        -------

        model_flux: array-like
            Matrix containing model fluxes for all SNe at all time-steps

        """
        num_batch = theta.shape[0]
        num_observations = band_indices.shape[0]

        model_spectra = self.get_spectra(theta, AV, W0, W1, eps, RV, J_t, hsiao_interp)

        batch_indices = (
            jnp.arange(num_batch)
            .repeat(num_observations)
        ).astype(int)

        if lam_shift is not None:  # re-evaluate band weights on the per-band, rest-frame-shifted model grid
            lmap = jax.vmap(lambda x, xp, fp: jnp.interp(x, xp, fp, left=0), in_axes=(None, 0, 0), out_axes=0)
            new_model_wave = (self.model_wave[None, :, None]
                              + lam_shift[None, None, :] / (1 + z[:, None, None] + z_shift))
            new_model_wave = new_model_wave.transpose(0, 2, 1).reshape(
                (weights.shape[0] * weights.shape[2], weights.shape[1]), order='F')
            new_weights = weights.transpose(0, 2, 1).reshape(
                (weights.shape[0] * weights.shape[2], weights.shape[1]), order='F')
            new_weights = lmap(self.model_wave, new_model_wave, new_weights)
            new_weights = new_weights.reshape((weights.shape[0], weights.shape[2], weights.shape[1]),
                                              order='F').transpose(0, 2, 1)
            num = self.model_wave[None, :, None] * new_weights
            denom = jnp.sum(0.5 * (num[:, :-1, :] + num[:, 1:, :]) * self.dlambda[None, :, None], axis=1)
            weights = (num / denom[:, None, :]) * mw_ext[:, :, None] / (1 + z + z_shift)[:, None, None]

        obs_band_weights = (
            weights[batch_indices, :, band_indices.T.flatten()]
            .reshape((num_batch, num_observations, -1))
            .transpose(0, 2, 1)
        )

        if lam_shift is not None:  # trapezoidal integral to match the re-evaluated weights
            wspec = model_spectra * obs_band_weights
            model_flux = jnp.sum(0.5 * (wspec[:, :-1, :] + wspec[:, 1:, :]) * self.dlambda[None, :, None], axis=1).T
        else:
            model_flux = jnp.sum(model_spectra * obs_band_weights, axis=1).T

        mshift = mag_shift[band_indices] if mag_shift is not None else 0.
        model_flux = model_flux * 10 ** (-0.4 * (M0 + Ds + mshift))
        zps = self.zps[band_indices]
        offsets = self.offsets[band_indices]
        zp_flux = 10 ** (zps / 2.5)
        model_flux = (model_flux / zp_flux) * 10 ** (0.4 * (self.ZPT - offsets))  # Convert to FLUXCAL
        model_flux *= mask
        return model_flux

    def compute_fitprob(self, samples, batch_size=None):
        """
        Compute FITPROB for each SN using posterior mean parameters.

        Uses the BayeSN joint test statistic T = chi2_data + chi2_epsilon,
        where chi2_data is the standard flux chi-squared at the posterior mean
        and chi2_epsilon = sum(eps_tform_mean^2) penalizes extreme epsilon.

        Parameters
        ----------
        samples: dict
            Posterior samples dictionary with keys including 'theta', 'AV', 'tmax', 'Ds', 'eps_tform'

        Returns
        -------
        fitprob : array (n_sne,)
            Goodness-of-fit probability for each SN
        fitchi2 : array (n_sne,)
            Joint test statistic T = chi2_data + chi2_epsilon
        ndof : array (n_sne,)
            Effective degrees of freedom: N_obs + alpha*N_eps - N_params
        """
        from scipy.stats import chi2 as chi2_dist

        n_sne = self.data.shape[-1]

        # --- 1. Posterior means ---
        theta_mean = np.array(samples['theta'].mean(axis=(0, 1)))
        AV_mean = np.array(samples['AV'].mean(axis=(0, 1)))
        tmax_mean = np.array(samples['tmax'].mean(axis=(0, 1)))
        Ds_mean = np.array(samples['Ds'].mean(axis=(0, 1)))

        # eps_tform: (n_chains, n_samples, N_knots_sig, n_sne) -> mean -> (N_knots_sig, n_sne)
        eps_tform_mean = np.array(samples['eps_tform'].mean(axis=(0, 1)))
        # Reconstruct eps via L_Sigma transform (mirrors fit_model_globalRV lines 864-869)
        eps = np.matmul(self.L_Sigma, eps_tform_mean)
        eps = eps.T
        eps = eps.reshape(
            (n_sne, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F'
        )
        eps_full = jnp.zeros((n_sne, self.l_knots.shape[0], self.tau_knots.shape[0]))
        eps_full = eps_full.at[:, 1:-1, :].set(eps)

        # RV: per-SN from posterior (popRV) or global scalar (globalRV)
        if self.model_type == 'pop_RV':
            if 'Rv' in samples:
                RV = np.array(samples['Rv'].mean(axis=(0, 1)))
            else:  # guide emits the RV_tform latent; map it back through the population prior
                rvt = np.array(samples['RV_tform'].mean(axis=(0, 1)))
                phi = float(norm.cdf((self.trunc_val - self.mu_R) / self.sigma_R))
                RV = np.array(self.mu_R + self.sigma_R * ndtri(phi + rvt * (1 - phi)))
        elif 'RV' in samples:
            RV = np.array(samples['RV'].mean(axis=(0, 1)))
        else:
            RV = self.RV

        # --- 2. Rebuild J_t and hsiao_interp at posterior mean tmax ---
        obs_times = self.data[0, ...]
        t = obs_times - tmax_mean[None, :]
        hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
        keep_shape = t.shape
        t_flat = t.flatten(order='F')
        J_t = self.J_t_map(t_flat, self.tau_knots, self.KD_t).reshape(
            (*keep_shape, self.tau_knots.shape[0]), order='F'
        ).transpose(1, 2, 0)

        # --- 3. Inputs in (N_obs, n_sne) convention ---
        band_indices = self.data[4, :, :].astype(int)
        mask = self.data[9, :, :].astype(bool)

        # --- 4. Model flux — batched over SN axis to keep peak memory bounded ---
        bs = batch_size if batch_size is not None else n_sne
        rv_is_array = isinstance(RV, (np.ndarray, jnp.ndarray)) and getattr(RV, 'ndim', 0) > 0
        chunks = []
        for lo in range(0, n_sne, bs):
            hi = min(lo + bs, n_sne)
            chunk = self.get_flux_batch(
                self.M0, theta_mean[lo:hi], AV_mean[lo:hi], self.W0, self.W1,
                eps_full[lo:hi], Ds_mean[lo:hi],
                RV[lo:hi] if rv_is_array else RV,
                band_indices[:, lo:hi], mask[:, lo:hi],
                J_t[lo:hi], hsiao_interp[:, :, lo:hi], self.band_weights[lo:hi],
            )
            chunks.append(np.asarray(chunk))
        model_flux = np.concatenate(chunks, axis=-1)

        # --- 5. chi2_data ---
        obs_flux = self.data[1, :, :]
        obs_err = self.data[2, :, :]
        residuals_sq = (obs_flux - model_flux) ** 2
        chi2_per_obs = jnp.where(mask, residuals_sq / obs_err ** 2, 0.0)
        chi2_data = jnp.sum(chi2_per_obs, axis=0)

        # --- 6. chi2_epsilon: sum of squared whitened epsilon ---
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        chi2_epsilon = np.sum(eps_tform_mean ** 2, axis=0)

        # --- 7. Joint statistic, NDOF, FITPROB ---
        T_joint = np.array(chi2_data) + chi2_epsilon
        # NDOF = N_obs + alpha*N_eps - N_params.
        # Physical params (tmax, theta, AV, Ds, +RV) consume DOF from data.
        # Epsilon knots are prior-constrained, so their effective DOF is
        # between 0 (fully free) and N_knots_sig (fully prior-determined).
        # alpha=0.75 calibrated on Foundation DR1 sample.
        alpha = 0.75
        n_params = 4 + (1 if 'RV' in samples else 0)
        ndof = (np.sum(np.array(mask), axis=0) + alpha * N_knots_sig - n_params).astype(int)

        fitprob = np.where(
            (ndof > 0) & (T_joint > 0),
            chi2_dist.sf(T_joint, ndof),
            1.0
        )

        return fitprob, T_joint, ndof

    def get_mag_batch(self, M0, theta, AV, W0, W1, eps, Ds, RV, band_indices, mask, J_t, hsiao_interp, weights):
        """
        Calculates observer-frame magnitudes for given parameter values

        Parameters
        ----------
        M0: float or array-like
            Normalising constant to scale Hsiao template to correct order of magnitude. Typically fixed to -19.5
            although can be inferred separately for different bins in a mass split analysis
        theta: array-like
            Set of theta values for each SN
        AV: array-like
            Set of host extinction values for each SN
        W0: array-like
            Global W0 matrix
        W1: array-like
            Global W1 matrix
        eps: array-like
            Set of epsilon values for each SN, describing residual colour variation
        Ds: array-like
            Set of distance moduli for each SN
        RV: float
            Global R_V value for host extinction (need to allow this to be variable in future)
        band_indices: array-like
            Array containing indices describing which filter each observation is in
        mask: array-like
            Array containing mask describing whether observations should contribute to the posterior
        J_t: array-like
            Matrix for cubic spline interpolation in time axis for each SN
        hsiao_interp: array-like
            Array containing Hsiao template spectra for each t value, comprising model for previous day, next day and
            t % 1 to allow for linear interpolation
        weights: array_like
            Array containing band weights to use for photometry

        Returns
        -------

        model_mag: array-like
            Matrix containing model magnitudes for all SNe at all time-steps
        """
        model_flux = self.get_flux_batch(M0, theta, AV, W0, W1, eps, Ds, RV, band_indices, mask, J_t, hsiao_interp, weights)
        model_flux = model_flux + (1 - mask) * 0.01  # Masked data points are set to 0, set them to a small value
        # to avoid nans when logging

        model_mag = - 2.5 * jnp.log10(model_flux) + self.ZPT
        model_mag *= mask  # Re-apply mask

        return model_mag

    @staticmethod
    def spline_coeffs_irr_step(x_now, x, invkd):
        """
        Vectorized version of cubic spline coefficient calculator found in spline_utils

        Parameters
        ----------
        x_now: array-like
            Current x location to calculate spline knots for
        x: array-like
            Numpy array containing the locations of the spline knots.
        invkd: array-like
            Precomputed matrix for generating second derivatives. Can be obtained
            from the output of ``spline_utils.invKD_irr``.

        Returns
        -------

        X: Set of spline coefficients for each x knot

        """
        X = jnp.zeros_like(x)
        up_extrap = x_now > x[-1]
        down_extrap = x_now < x[0]
        interp = 1 - up_extrap - down_extrap

        h = x[-1] - x[-2]
        a = (x[-1] - x_now) / h
        b = 1 - a
        f = (x_now - x[-1]) * h / 6.0

        X = X.at[-2].set(X[-2] + a * up_extrap)
        X = X.at[-1].set(X[-1] + b * up_extrap)
        X = X.at[:].set(X[:] + f * invkd[-2, :] * up_extrap)

        h = x[1] - x[0]
        b = (x_now - x[0]) / h
        a = 1 - b
        f = (x_now - x[0]) * h / 6.0

        X = X.at[0].set(X[0] + a * down_extrap)
        X = X.at[1].set(X[1] + b * down_extrap)
        X = X.at[:].set(X[:] - f * invkd[1, :] * down_extrap)

        q = jnp.argmax(x_now < x) - 1
        h = x[q + 1] - x[q]
        a = (x[q + 1] - x_now) / h
        b = 1 - a
        c = ((a ** 3 - a) / 6) * h ** 2
        d = ((b ** 3 - b) / 6) * h ** 2

        X = X.at[q].set(X[q] + a * interp)
        X = X.at[q + 1].set(X[q + 1] + b * interp)
        X = X.at[:].set(X[:] + c * invkd[q, :] * interp + d * invkd[q + 1, :] * interp)

        return X

    def fit_model_uniformRV(self, obs, weights, fix_tmax=False, fix_theta=False, theta_val=0, fix_AV=False, AV_val=0):
        """
        Numpyro model used for fitting latent SN properties with single global RV. Will fit for time of maximum as well
        as theta, epsilon, AV and distance modulus.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band-weights to calculate photometry
        fix_tmax: Boolean, optional
            If True, tmax will be fixed to fiducial value and will not be inferred. Defaults to False
        fix_theta: Boolean, optional
            If True, theta will be fixed to value specified by theta_val. Defaults to False.
        theta_val: float or array-like, optional
            Value to fix theta to, if fix_theta=True. Defaults to 0
        fix_AV: Boolean, optional
            If True, AV will be fixed to value specified by theta_AV. Defaults to False.
        AV_val: float or array-like, optional
            Value to fix AV to, if fix_AV=True. Defaults to 0

        Returns
        -------

        """
        sample_size = obs.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))
            theta = theta * (1 - fix_theta) + theta_val * fix_theta
            AV = numpyro.sample(f'AV', dist.Exponential(1 / self.tauA))
            AV = AV * (1 - fix_AV) + AV_val * fix_AV
            RV = numpyro.sample('RV', dist.Uniform(1, 6))
            tmax = numpyro.sample('tmax', dist.Uniform(-10, 10))
            tmax = tmax * (1 - fix_tmax)
            t = obs[0, ...] - tmax[None, sn_index]
            hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = self.J_t_map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]),
                                                                     order='F').transpose(1, 2, 0)
            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            # eps = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            band_indices = obs[-6, :, sn_index].astype(int).T
            muhat = obs[-3, 0, sn_index]
            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5
            Ds_err = jnp.sqrt(muhat_err * muhat_err + self.sigma0 * self.sigma0)
            # Ds = numpyro.sample('Ds', dist.ImproperUniform(dist.constraints.greater_than(0), (), event_shape=()))
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))  # Ds_err
            flux = self.get_flux_batch(self.M0, theta, AV, self.W0, self.W1, eps, Ds, RV, band_indices, mask,
                                       J_t, hsiao_interp, weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T),
                               obs=obs[1, :, sn_index].T)

    def fit_model_globalRV(self, obs, weights, fix_tmax=False, fix_theta=False, theta_val=0, fix_AV=False, AV_val=0):
        """
        Numpyro model used for fitting latent SN properties with single global RV. Will fit for time of maximum as well
        as theta, epsilon, AV and distance modulus.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band-weights to calculate photometry
        fix_tmax: Boolean, optional
            If True, tmax will be fixed to fiducial value and will not be inferred. Defaults to False
        fix_theta: Boolean, optional
            If True, theta will be fixed to value specified by theta_val. Defaults to False.
        theta_val: float or array-like, optional
            Value to fix theta to, if fix_theta=True. Defaults to 0
        fix_AV: Boolean, optional
            If True, AV will be fixed to value specified by theta_AV. Defaults to False.
        AV_val: float or array-like, optional
            Value to fix AV to, if fix_AV=True. Defaults to 0

        Returns
        -------

        """
        sample_size = obs.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))
            theta = theta * (1 - fix_theta) + theta_val * fix_theta
            AV = numpyro.sample(f'AV', dist.Exponential(1 / self.tauA))
            AV = AV * (1 - fix_AV) + AV_val * fix_AV
            tmax = numpyro.sample('tmax', dist.Uniform(-10, 10))
            tmax = tmax * (1 - fix_tmax)
            t = obs[0, ...] - tmax[None, sn_index]
            hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = self.J_t_map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]),
                                                                     order='F').transpose(1, 2, 0)
            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            # eps = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            band_indices = obs[-6, :, sn_index].astype(int).T
            muhat = obs[-3, 0, sn_index]
            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5
            Ds_err = jnp.sqrt(muhat_err * muhat_err + self.sigma0 * self.sigma0)
            # Ds = numpyro.sample('Ds', dist.ImproperUniform(dist.constraints.greater_than(0), (), event_shape=()))
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))  # Ds_err
            flux = self.get_flux_batch(self.M0, theta, AV, self.W0, self.W1, eps, Ds, self.RV, band_indices, mask,
                                       J_t, hsiao_interp, weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T),
                               obs=obs[1, :, sn_index].T)

    def fit_model_noeps(self, obs, weights, mw_ext=None, mw_ebv=None, mw_dA_dRV=None, dbw_dz=None, dmw_dz=None, params=None,
                        fix_tmax=False, fix_theta=False, theta_val=0, fix_AV=False, AV_val=0, prior_only=False):
        """
        Numpyro model used for the eps-free Stage-1 MAP. Branches on self.model_type for RV (a single global RV for
        fixed_RV, or a per-SN RV drawn from the mu_R/sigma_R population for pop_RV). Will fit for time of maximum as well
        as theta, AV and distance modulus. If params is given, its entries (W0, W1, sigma0, tauA, RV or
        mu_R/sigma_R, lam_shift, mag_shift) replace the corresponding self.* so the log-posterior is differentiable
        w.r.t. them for systematics; with params=None the model is unchanged.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band-weights to calculate photometry
        fix_tmax: Boolean, optional
            If True, tmax will be fixed to fiducial value and will not be inferred. Defaults to False
        fix_theta: Boolean, optional
            If True, theta will be fixed to value specified by theta_val. Defaults to False.
        theta_val: float or array-like, optional
            Value to fix theta to, if fix_theta=True. Defaults to 0
        fix_AV: Boolean, optional
            If True, AV will be fixed to value specified by theta_AV. Defaults to False.
        AV_val: float or array-like, optional
            Value to fix AV to, if fix_AV=True. Defaults to 0
        prior_only: Boolean, optional
            If True, return after sampling all latents and skip the data-likelihood. Used by
            _prior_pot to compute the prior log-density without running the flux computation.
            Defaults to False.

        Returns
        -------

        """
        params = params or {}
        W0, W1 = params.get('W0', self.W0), params.get('W1', self.W1)
        tauA, sigma0 = params.get('tauA', self.tauA), params.get('sigma0', self.sigma0)
        lam_shift, mag_shift = params.get('lam_shift', self._lam_shift), params.get('mag_shift', self._mag_shift)
        if 'mwebv_scale' in params or 'mwebv_shift' in params:
            # A_lam is linear in E(B-V), so E(B-V) -> scale*E(B-V) + shift is one power of the transmission
            scale = params.get('mwebv_scale', 1.0) + params.get('mwebv_shift', 0.0) / mw_ebv[:, None]
            mw_ext = mw_ext ** scale
        if 'mw_rv_shift' in params:  # R_V changes the law's shape, so it needs the precomputed dA/dR_V
            mw_ext = mw_ext * 10 ** (-0.4 * params['mw_rv_shift'] * mw_dA_dRV)
        sample_size = obs.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        if self.model_type == 'pop_RV':
            mu_R, sigma_R = params.get('mu_R', self.mu_R), params.get('sigma_R', self.sigma_R)
            phi_alpha_R = norm.cdf((self.trunc_val - mu_R) / sigma_R)

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))
            theta = theta * (1 - fix_theta) + theta_val * fix_theta
            AV = numpyro.sample(f'AV', dist.Exponential(1 / tauA))
            AV = AV * (1 - fix_AV) + AV_val * fix_AV
            tmax = numpyro.sample('tmax', dist.Uniform(-10, 10))
            tmax = tmax * (1 - fix_tmax)
            if self.model_type == 'pop_RV':
                RV_tform = numpyro.sample('RV_tform', dist.Uniform(0, 1))
                RV = numpyro.deterministic('Rv', mu_R + sigma_R * ndtri(phi_alpha_R + RV_tform * (1 - phi_alpha_R)))
            else:
                RV = params.get('RV', self.RV)
            z_shift = params.get('redshift_final_shift', 0.0)
            if 'redshift_final_shift' in params:  # z-dependent arrays, to first order
                weights = weights + z_shift * dbw_dz
                mw_ext = mw_ext + z_shift * dmw_dz
            t = obs[0, ...] * (1 + obs[-5, 0, sn_index]) / (1 + obs[-5, 0, sn_index] + z_shift)
            t = t - tmax[None, sn_index]
            hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = self.J_t_map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]),
                                                                     order='F').transpose(1, 2, 0)
            eps = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            band_indices = obs[-6, :, sn_index].astype(int).T
            muhat = obs[-3, 0, sn_index]
            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5
            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))  # Ds_err
            if prior_only:
                return
            zb = obs[-5, 0, sn_index] if lam_shift is not None else None
            flux = self.get_flux_batch(self.M0, theta, AV, W0, W1, eps, Ds, RV, band_indices, mask,
                                       J_t, hsiao_interp, weights, z=zb, lam_shift=lam_shift, mag_shift=mag_shift,
                                       mw_ext=mw_ext, z_shift=z_shift)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T),
                               obs=obs[1, :, sn_index].T)

    def fit_model_vi(self, obs, weights, mw_ext=None, mw_ebv=None, mw_dA_dRV=None, dbw_dz=None, dmw_dz=None, params=None,
                     prior_only=False):
        """
        Numpyro model used for fitting SN properties assuming fixed global properties from a trained model. Will fit for
        tmax as well as theta, epsilon, Av and distance modulus. This model is slightly modified for ZLTN VI.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band-weights to calculate photometry
        prior_only: Boolean, optional
            If True, return after sampling all latents and skip the data-likelihood, i.e. the
            get_flux_batch call and the obs sample. Used by _prior_pot to compute the prior
            log-density without running the model's flux computation. Defaults to False.

        """
        params = params or {}
        W0, W1 = params.get('W0', self.W0), params.get('W1', self.W1)
        L_Sigma = params.get('L_Sigma', self.L_Sigma)
        tauA, sigma0 = params.get('tauA', self.tauA), params.get('sigma0', self.sigma0)
        lam_shift, mag_shift = params.get('lam_shift', self._lam_shift), params.get('mag_shift', self._mag_shift)
        if 'mwebv_scale' in params or 'mwebv_shift' in params:
            # A_lam is linear in E(B-V), so E(B-V) -> scale*E(B-V) + shift is one power of the transmission
            scale = params.get('mwebv_scale', 1.0) + params.get('mwebv_shift', 0.0) / mw_ebv[:, None]
            mw_ext = mw_ext ** scale
        if 'mw_rv_shift' in params:  # R_V changes the law's shape, so it needs the precomputed dA/dR_V
            mw_ext = mw_ext * 10 ** (-0.4 * params['mw_rv_shift'] * mw_dA_dRV)
        sample_size = obs.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        if self.model_type == 'pop_RV':
            mu_R, sigma_R = params.get('mu_R', self.mu_R), params.get('sigma_R', self.sigma_R)
            phi_alpha_R = norm.cdf((self.trunc_val - mu_R) / sigma_R)

        with numpyro.plate('SNe', sample_size) as sn_index:
            AV = numpyro.sample(f'AV', My_Exponential(1 / tauA))
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))
            tmax = numpyro.sample('tmax', dist.Uniform(-10, 10))
            if self.model_type == 'pop_RV':
                RV_tform = numpyro.sample('RV_tform', dist.Uniform(0, 1))
                RV = numpyro.deterministic('Rv', mu_R + sigma_R * ndtri(phi_alpha_R + RV_tform * (1 - phi_alpha_R)))
            else:
                RV = params.get('RV', self.RV)

            z_shift = params.get('redshift_final_shift', 0.0)
            if 'redshift_final_shift' in params:  # z-dependent arrays, to first order
                weights = weights + z_shift * dbw_dz
                mw_ext = mw_ext + z_shift * dmw_dz
            t = obs[0, ...] * (1 + obs[-5, 0, sn_index]) / (1 + obs[-5, 0, sn_index] + z_shift)
            t = t - tmax[None, sn_index]
            hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = self.J_t_map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]),
                                                                     order='F').transpose(1, 2, 0)
            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            band_indices = obs[-6, :, sn_index].astype(int).T
            muhat = obs[-3, 0, sn_index]
            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5
            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)

            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))  # Ds_err
            if prior_only:
                return
            zb = obs[-5, 0, sn_index] if lam_shift is not None else None
            flux = self.get_flux_batch(self.M0, theta, AV, W0, W1, eps, Ds, RV, band_indices, mask,
                                       J_t, hsiao_interp, weights, z=zb, lam_shift=lam_shift, mag_shift=mag_shift,
                                       mw_ext=mw_ext, z_shift=z_shift)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T),
                               obs=obs[1, :, sn_index].T)

    def fit_model_popRV(self, obs, weights, fix_tmax=False, fix_theta=False, theta_val=0, fix_AV=False, AV_val=0):
        """
        Numpyro model used for fitting latent SN properties with a truncated Gaussian prior on RV. Will fit for time of
        maximum as well as theta, epsilon, AV, RV and distance modulus.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band-weights to calculate photometry
        fix_tmax: Boolean, optional
            If True, tmax will be fixed to fiducial value and will not be inferred. Defaults to False
        fix_theta: Boolean, optional
            If True, theta will be fixed to value specified by theta_val. Defaults to False.
        theta_val: float or array-like, optional
            Value to fix theta to, if fix_theta=True. Defaults to 0
        fix_AV: Boolean, optional
            If True, AV will be fixed to value specified by theta_AV. Defaults to False.
        AV_val: float or array-like, optional
            Value to fix AV to, if fix_AV=True. Defaults to 0

        """
        sample_size = obs.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        phi_alpha_R = norm.cdf((self.trunc_val - self.mu_R) / self.sigma_R)

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))
            theta = theta * (1 - fix_theta) + theta_val * fix_theta
            AV = numpyro.sample(f'AV', dist.Exponential(1 / self.tauA))
            AV = AV * (1 - fix_AV) + AV_val * fix_AV
            tmax = numpyro.sample('tmax', dist.Uniform(-10, 10))
            tmax = tmax * (1 - fix_tmax)
            RV_tform = numpyro.sample('RV_tform', dist.Uniform(0, 1))
            RV = numpyro.deterministic('RV',
                                       self.mu_R + self.sigma_R * ndtri(phi_alpha_R + RV_tform * (1 - phi_alpha_R)))

            t = obs[0, ...] - tmax[None, sn_index]
            hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = self.J_t_map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]),
                                                                     order='F').transpose(1, 2, 0)
            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            # eps = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            band_indices = obs[-6, :, sn_index].astype(int).T
            muhat = obs[-3, 0, sn_index]
            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5
            Ds_err = jnp.sqrt(muhat_err * muhat_err + self.sigma0 * self.sigma0)
            # Ds = numpyro.sample('Ds', dist.ImproperUniform(dist.constraints.greater_than(0), (), event_shape=()))
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))  # Ds_err
            flux = self.get_flux_batch(self.M0, theta, AV, self.W0, self.W1, eps, Ds, RV, band_indices, mask,
                                       J_t, hsiao_interp, weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T),
                               obs=obs[1, :, sn_index].T)  # _{sn_index}

    def fit_model_popRV_vi(self, obs, weights):
        """
        Numpyro model used for fitting latent SN properties with a truncated Gaussian prior on RV. Will fit for time of
        maximum as well as theta, epsilon, AV, RV and distance modulus. This model is slightly modified for ZLTN VI.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band-weights to calculate photometry

        """
        sample_size = obs.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        phi_alpha_R = norm.cdf((self.trunc_val - self.mu_R) / self.sigma_R)

        with numpyro.plate('SNe', sample_size) as sn_index:
            AV = numpyro.sample(f'AV', My_Exponential(1 / self.tauA))
            RV_tform = numpyro.sample('RV_tform', dist.Uniform(0, 1))
            RV = numpyro.deterministic('Rv',
                                       self.mu_R + self.sigma_R * ndtri(phi_alpha_R + RV_tform * (1 - phi_alpha_R)))
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))
            tmax = numpyro.sample('tmax', dist.Uniform(-10, 10))

            t = obs[0, ...] - tmax[None, sn_index]
            hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = self.J_t_map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]),
                                                                     order='F').transpose(1, 2, 0)
            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            # eps = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            band_indices = obs[-6, :, sn_index].astype(int).T
            muhat = obs[-3, 0, sn_index]
            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5
            Ds_err = jnp.sqrt(muhat_err * muhat_err + self.sigma0 * self.sigma0)

            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))  # Ds_err
            flux = self.get_flux_batch(self.M0, theta, AV, self.W0, self.W1, eps, Ds, RV, band_indices, mask,
                                       J_t, hsiao_interp, weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T),
                               obs=obs[1, :, sn_index].T)

    def train_model_globalRV(self, obs, weights):
        """
        Numpyro model used for training to learn global parameters, assuming a single global RV

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band weights based on filter responses and MW extinction curves for numerical flux integrals

        """
        sample_size = self.data.shape[-1]
        N_knots = self.l_knots.shape[0] * self.tau_knots.shape[0]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        W_mu = jnp.zeros(N_knots)
        W0 = numpyro.sample('W0', dist.MultivariateNormal(W_mu, jnp.eye(N_knots)))
        W1 = numpyro.sample('W1', dist.MultivariateNormal(W_mu, jnp.eye(N_knots)))
        W0 = jnp.reshape(W0, (self.l_knots.shape[0], self.tau_knots.shape[0]), order='F')
        W1 = jnp.reshape(W1, (self.l_knots.shape[0], self.tau_knots.shape[0]), order='F')

        # sigmaepsilon = numpyro.sample('sigmaepsilon', dist.HalfNormal(1 * jnp.ones(N_knots_sig)))
        sigmaepsilon_tform = numpyro.sample('sigmaepsilon_tform',
                                            dist.Uniform(0, (jnp.pi / 2.) * jnp.ones(N_knots_sig)))
        sigmaepsilon = numpyro.deterministic('sigmaepsilon', 1. * jnp.tan(sigmaepsilon_tform))
        L_Omega = numpyro.sample('L_Omega', dist.LKJCholesky(N_knots_sig))
        L_Sigma = jnp.matmul(jnp.diag(sigmaepsilon), L_Omega)

        # sigma0 = numpyro.sample('sigma0', dist.HalfCauchy(0.1))
        sigma0_tform = numpyro.sample('sigma0_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0 = numpyro.deterministic('sigma0', 0.1 * jnp.tan(sigma0_tform))

        RV = numpyro.sample('RV', dist.Uniform(1, 5))

        # tauA = numpyro.sample('tauA', dist.HalfCauchy())
        tauA_tform = numpyro.sample('tauA_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA = numpyro.deterministic('tauA', jnp.tan(tauA_tform))

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))  # _{sn_index}
            AV = numpyro.sample(f'AV', dist.Exponential(1 / tauA))

            eps_mu = jnp.zeros(N_knots_sig)
            # eps = numpyro.sample('eps', dist.MultivariateNormal(eps_mu, scale_tril=L_Sigma))
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            # eps = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))

            band_indices = obs[-6, :, sn_index].astype(int).T
            redshift = obs[-5, 0, sn_index]
            redshift_error = obs[-4, 0, sn_index]
            muhat = obs[-3, 0, sn_index]

            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5 / (redshift * jnp.log(10)) * jnp.sqrt(
                jnp.power(redshift_error, 2) + np.power(self.sigma_pec, 2))
            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)

            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))
            flux = self.get_mag_batch(self.M0, theta, AV, W0, W1, eps, Ds, RV, band_indices, mask, self.J_t, self.hsiao_interp,
                                      weights)

            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T), obs=obs[1, :, sn_index].T)

    def train_model_popRV(self, obs, weights):
        """
        Numpyro model used for training to learn global parameters with a truncated Gaussian RV distribution

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band weights based on filter responses and MW extinction curves for numerical flux integrals

        """
        sample_size = self.data.shape[-1]
        N_knots = self.l_knots.shape[0] * self.tau_knots.shape[0]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        W_mu = jnp.zeros(N_knots)
        W0 = numpyro.sample('W0', dist.MultivariateNormal(W_mu, jnp.eye(N_knots)))
        W1 = numpyro.sample('W1', dist.MultivariateNormal(W_mu, jnp.eye(N_knots)))
        W0 = jnp.reshape(W0, (self.l_knots.shape[0], self.tau_knots.shape[0]), order='F')
        W1 = jnp.reshape(W1, (self.l_knots.shape[0], self.tau_knots.shape[0]), order='F')

        # sigmaepsilon = numpyro.sample('sigmaepsilon', dist.HalfNormal(1 * jnp.ones(N_knots_sig)))
        sigmaepsilon_tform = numpyro.sample('sigmaepsilon_tform',
                                            dist.Uniform(0, (jnp.pi / 2.) * jnp.ones(N_knots_sig)))
        sigmaepsilon = numpyro.deterministic('sigmaepsilon', 1. * jnp.tan(sigmaepsilon_tform))
        L_Omega = numpyro.sample('L_Omega', dist.LKJCholesky(N_knots_sig))
        L_Sigma = jnp.matmul(jnp.diag(sigmaepsilon), L_Omega)

        # sigma0 = numpyro.sample('sigma0', dist.HalfCauchy(0.1))
        sigma0_tform = numpyro.sample('sigma0_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0 = numpyro.deterministic('sigma0', 0.1 * jnp.tan(sigma0_tform))

        mu_R = numpyro.sample('mu_R', dist.Uniform(1, 5))
        sigma_R = numpyro.sample('sigma_R', dist.HalfNormal(2))
        phi_alpha_R = norm.cdf((self.trunc_val - mu_R) / sigma_R)

        # tauA = numpyro.sample('tauA', dist.HalfCauchy())
        tauA_tform = numpyro.sample('tauA_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA = numpyro.deterministic('tauA', jnp.tan(tauA_tform))

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))  # _{sn_index}
            AV = numpyro.sample(f'AV', dist.Exponential(1 / tauA))
            RV_tform = numpyro.sample('RV_tform', dist.Uniform(0, 1))
            RV = numpyro.deterministic('Rv_LM', mu_R + sigma_R * ndtri(phi_alpha_R + RV_tform * (1 - phi_alpha_R)))

            eps_mu = jnp.zeros(N_knots_sig)
            # eps = numpyro.sample('eps', dist.MultivariateNormal(eps_mu, scale_tril=L_Sigma))
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            # eps = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))

            band_indices = obs[-6, :, sn_index].astype(int).T
            redshift = obs[-5, 0, sn_index]
            redshift_error = obs[-4, 0, sn_index]
            muhat = obs[-3, 0, sn_index]

            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5 / (redshift * jnp.log(10)) * jnp.sqrt(
                jnp.power(redshift_error, 2) + np.power(self.sigma_pec, 2))
            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))
            flux = self.get_mag_batch(self.M0, theta, AV, W0, W1, eps, Ds, RV, band_indices, mask, self.J_t, self.hsiao_interp,
                                      weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T), obs=obs[1, :, sn_index].T)

    def dust_model(self, obs, weights):
        """
        Numpryo model used to infer dust properties conditioned on fixed SN population parameters from a previously
        trained model.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band weights based on filter responses and MW extinction curves for numerical flux integrals

        Returns
        -------

        """
        sample_size = self.data.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]

        mu_R = numpyro.sample('mu_R', dist.Uniform(1.2, 6))
        sigma_R = numpyro.sample('sigma_R', dist.HalfNormal(2))
        phi_alpha_R = norm.cdf((1.2 - mu_R) / sigma_R)
        sigma0_tform = numpyro.sample('sigma0_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0 = numpyro.deterministic('sigma0', 0.1 * jnp.tan(sigma0_tform))

        tauA_tform = numpyro.sample('tauA_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA = numpyro.deterministic('tauA', jnp.tan(tauA_tform))

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))  # _{sn_index}
            Av = numpyro.sample(f'AV', dist.Exponential(1 / tauA))

            Rv_tform = numpyro.sample('Rv_tform', dist.Uniform(0, 1))
            Rv = numpyro.deterministic('Rv', mu_R + sigma_R * ndtri(phi_alpha_R + Rv_tform * (1 - phi_alpha_R)))

            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)

            band_indices = obs[-6, :, sn_index].astype(int).T
            redshift = obs[-5, 0, sn_index]
            redshift_error = obs[-4, 0, sn_index]
            muhat = obs[-3, 0, sn_index]
            ebv = obs[-2, 0, sn_index]

            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5 / (redshift * jnp.log(10)) * jnp.sqrt(
                jnp.power(redshift_error, 2) + np.power(self.sigma_pec, 2))
            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))
            flux = self.get_flux_batch(self.M0, theta, Av, self.W0, self.W1, eps, Ds, Rv, band_indices, mask, self.J_t, self.hsiao_interp,
                                       weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T), obs=obs[1, :, sn_index].T)

    def dust_redshift_model(self, obs, weights):
        """
        Numpryo model used to infer dust properties conditioned on fixed SN population parameters from a previously
        trained model, allowing the mean of the RV and AV distributions to linearly evolve with redshift.

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band weights based on filter responses and MW extinction curves for numerical flux integrals

        Returns
        -------

        """
        sample_size = self.data.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]

        mu_R_0 = numpyro.sample('mu_R_0', dist.Uniform(1.2, 6))
        sigma_R = numpyro.sample('sigma_R', dist.HalfNormal(2))
        phi_alpha_R = norm.cdf((1.2 - mu_R_0) / sigma_R)

        mu_z_grad = numpyro.sample('mu_grad', dist.Uniform(1.2 - mu_R_0, 6 - mu_R_0))

        sigma0_tform = numpyro.sample('sigma0_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0 = numpyro.deterministic('sigma0', 0.1 * jnp.tan(sigma0_tform))

        tauA_tform = numpyro.sample('tauA_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA = numpyro.deterministic('tauA', jnp.tan(tauA_tform))
        tau_z_grad = numpyro.sample('tau_z_grad', dist.Uniform(-0.5, 0.5))

        with numpyro.plate('SNe', sample_size) as sn_index:
            band_indices = obs[-6, :, sn_index].astype(int).T
            redshift = obs[-5, 0, sn_index]
            redshift_error = obs[-4, 0, sn_index]
            muhat = obs[-3, 0, sn_index]
            ebv = obs[-2, 0, sn_index]

            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5 / (redshift * jnp.log(10)) * jnp.sqrt(
                jnp.power(redshift_error, 2) + np.power(self.sigma_pec, 2))

            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)

            mu_R = mu_R_0 + redshift * mu_z_grad
            tauA = tauA + redshift * tau_z_grad

            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))  # _{sn_index}
            Av = numpyro.sample(f'AV', dist.Exponential(1 / tauA))
            Rv_tform = numpyro.sample('Rv_tform', dist.Uniform(0, 1))
            Rv = numpyro.deterministic('Rv', mu_R + sigma_R * ndtri(phi_alpha_R + Rv_tform * (1 - phi_alpha_R)))

            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)

            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))
            flux = self.get_flux_batch(self.M0, theta, Av, self.W0, self.W1, eps, Ds, Rv, band_indices, mask, self.J_t, self.hsiao_interp,
                                       weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T), obs=obs[1, :, sn_index].T)

    def dust_model_split_mag(self, obs, weights):
        """
        Numpryo model used to infer dust properties conditioned on fixed SN population parameters from a previously
        trained model, split into different mass bins above and below 10^10 solar masses. This model allows for a
        constant intrinsic magnitude offset between the two mass bins

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band weights based on filter responses and MW extinction curves for numerical flux integrals

        """
        sample_size = self.data.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]

        mu_R_HM = numpyro.sample('mu_R_HM', dist.Uniform(1.2, 6))
        sigma_R_HM = numpyro.sample('sigma_R_HM', dist.HalfNormal(2))
        phi_alpha_R_HM = norm.cdf((1.2 - mu_R_HM) / sigma_R_HM)

        mu_R_LM = numpyro.sample('mu_R_LM', dist.Uniform(1.2, 6))
        sigma_R_LM = numpyro.sample('sigma_R_LM', dist.HalfNormal(2))
        phi_alpha_R_LM = norm.cdf((1.2 - mu_R_LM) / sigma_R_LM)

        tauA_HM_tform = numpyro.sample('tauA_HM_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA_HM = numpyro.deterministic('tauA_HM', jnp.tan(tauA_HM_tform))

        tauA_LM_tform = numpyro.sample('tauA_LM_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA_LM = numpyro.deterministic('tauA_LM', jnp.tan(tauA_LM_tform))

        sigma0_HM_tform = numpyro.sample('sigma0_HM_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0_HM = numpyro.deterministic('sigma0_HM', 0.1 * jnp.tan(sigma0_HM_tform))

        sigma0_LM_tform = numpyro.sample('sigma0_LM_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0_LM = numpyro.deterministic('sigma0_LM', 0.1 * jnp.tan(sigma0_LM_tform))

        M_step_HM = numpyro.sample('M_step_HM', dist.Uniform(-0.2, 0.2))
        M_step_LM = numpyro.sample('M_step_LM', dist.Uniform(-0.2, 0.2))

        mass = obs[-7, 0, :]
        M_split = 10  # Hardcoded for now, should make this customisable
        HM_flag = mass > M_split

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0, 1.0))

            Av_LM = numpyro.sample(f'AV_LM', dist.Exponential(1 / tauA_LM))
            Av_HM = numpyro.sample(f'AV_HM', dist.Exponential(1 / tauA_HM))
            Av = numpyro.deterministic('AV', HM_flag * Av_HM + (1 - HM_flag) * Av_LM)

            Rv_tform_HM = numpyro.sample('Rv_tform_HM', dist.Uniform(0, 1))
            Rv_HM = numpyro.deterministic('Rv_HM', mu_R_HM + sigma_R_HM * ndtri(phi_alpha_R_HM + Rv_tform_HM * (1 - phi_alpha_R_HM)))
            Rv_tform_LM = numpyro.sample('Rv_tform_LM', dist.Uniform(0, 1))
            Rv_LM = numpyro.deterministic('Rv_LM', mu_R_LM + sigma_R_LM * ndtri(
                phi_alpha_R_LM + Rv_tform_LM * (1 - phi_alpha_R_LM)))
            Rv = numpyro.deterministic('Rv', HM_flag * Rv_HM + (1 - HM_flag) * Rv_LM)

            M0 = self.M0 * jnp.ones_like(Rv) + HM_flag * M_step_HM + (1 - HM_flag) * M_step_LM

            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)

            sigma0 = HM_flag * sigma0_HM + (1 - HM_flag) * sigma0_LM

            band_indices = obs[-6, :, sn_index].astype(int).T
            redshift = obs[-5, 0, sn_index]
            redshift_error = obs[-4, 0, sn_index]
            muhat = obs[-3, 0, sn_index]
            ebv = obs[-2, 0, sn_index]

            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5 / (redshift * jnp.log(10)) * jnp.sqrt(
                jnp.power(redshift_error, 2) + np.power(self.sigma_pec, 2))
            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))
            flux = self.get_flux_batch(M0, theta, Av, self.W0, self.W1, eps, Ds, Rv, band_indices, mask, self.J_t, self.hsiao_interp,
                                       weights)
            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T), obs=obs[1, :, sn_index].T)

    def dust_model_split_sed(self, obs, weights):
        """
        Numpryo model used to infer dust properties conditioned on fixed SN population parameters from a previously
        trained model, split into different mass bins above and below 10^10 solar masses. This model allows for a
        intrinsic difference in baseline SED (independent of light curve stretch) between the two mass bins

        Parameters
        ----------
        obs: array-like
            Data to fit, from output of process_dataset
        weights: array-like
            Band weights based on filter responses and MW extinction curves for numerical flux integrals

        """
        sample_size = self.data.shape[-1]
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]

        N_knots = self.l_knots.shape[0] * self.tau_knots.shape[0]
        W_mu = jnp.zeros(N_knots)

        delW_HM = numpyro.sample('delW_HM', dist.MultivariateNormal(W_mu, 0.1 * jnp.eye(N_knots)))
        delW_LM = numpyro.sample('delW_LM', dist.MultivariateNormal(W_mu, 0.1 * jnp.eye(N_knots)))

        delW_HM = jnp.reshape(delW_HM, (self.l_knots.shape[0], self.tau_knots.shape[0]), order='F')
        delW_LM = jnp.reshape(delW_LM, (self.l_knots.shape[0], self.tau_knots.shape[0]), order='F')

        W0_HM = numpyro.deterministic('W0_HM', self.W0 + delW_HM)
        W0_LM = numpyro.deterministic('W0_LM', self.W0 + delW_LM)

        mu_R_HM = numpyro.sample('mu_R_HM', dist.Uniform(1.2, 6))
        sigma_R_HM = numpyro.sample('sigma_R_HM', dist.HalfNormal(2))
        phi_alpha_R_HM = norm.cdf((1.2 - mu_R_HM) / sigma_R_HM)

        mu_R_LM = numpyro.sample('mu_R_LM', dist.Uniform(1.2, 6))
        sigma_R_LM = numpyro.sample('sigma_R_LM', dist.HalfNormal(2))
        phi_alpha_R_LM = norm.cdf((1.2 - mu_R_LM) / sigma_R_LM)

        tauA_HM_tform = numpyro.sample('tauA_HM_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA_HM = numpyro.deterministic('tauA_HM', jnp.tan(tauA_HM_tform))

        tauA_LM_tform = numpyro.sample('tauA_LM_tform', dist.Uniform(0, jnp.pi / 2.))
        tauA_LM = numpyro.deterministic('tauA_LM', jnp.tan(tauA_LM_tform))

        sigma0_HM_tform = numpyro.sample('sigma0_HM_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0_HM = numpyro.deterministic('sigma0_HM', 0.1 * jnp.tan(sigma0_HM_tform))

        sigma0_LM_tform = numpyro.sample('sigma0_LM_tform', dist.Uniform(0, jnp.pi / 2.))
        sigma0_LM = numpyro.deterministic('sigma0_LM', 0.1 * jnp.tan(sigma0_LM_tform))

        mass = obs[-7, 0, :]
        M_split = 10
        HM_flag = mass > M_split

        with numpyro.plate('SNe', sample_size) as sn_index:
            theta = numpyro.sample(f'theta', dist.Normal(0., 1.))

            Av_LM = numpyro.sample(f'AV_LM', dist.Exponential(1 / tauA_LM))
            Av_HM = numpyro.sample(f'AV_HM', dist.Exponential(1 / tauA_HM))
            Av = numpyro.deterministic('AV', HM_flag * Av_HM + (1 - HM_flag) * Av_LM)

            Rv_tform_HM = numpyro.sample('Rv_tform_HM', dist.Uniform(0, 1))
            Rv_HM = numpyro.deterministic('Rv_HM', mu_R_HM + sigma_R_HM * ndtri(phi_alpha_R_HM + Rv_tform_HM * (1 - phi_alpha_R_HM)))
            Rv_tform_LM = numpyro.sample('Rv_tform_LM', dist.Uniform(0, 1))
            Rv_LM = numpyro.deterministic('Rv_LM', mu_R_LM + sigma_R_LM * ndtri(
                phi_alpha_R_LM + Rv_tform_LM * (1 - phi_alpha_R_LM)))
            Rv = numpyro.deterministic('Rv', HM_flag * Rv_HM + (1 - HM_flag) * Rv_LM)

            W0 = HM_flag[:, None, None] * W0_HM[None, ...] + (1 - HM_flag)[:, None, None] * W0_LM[None, ...]

            eps_mu = jnp.zeros(N_knots_sig)
            eps_tform = numpyro.sample('eps_tform', dist.MultivariateNormal(eps_mu, jnp.eye(N_knots_sig)))
            eps_tform = eps_tform.T
            eps = numpyro.deterministic('eps', jnp.matmul(self.L_Sigma, eps_tform))
            eps = eps.T
            eps = jnp.reshape(eps, (sample_size, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((sample_size, self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)

            sigma0 = HM_flag * sigma0_HM + (1 - HM_flag) * sigma0_LM

            band_indices = obs[-6, :, sn_index].astype(int).T
            redshift = obs[-5, 0, sn_index]
            redshift_error = obs[-4, 0, sn_index]
            muhat = obs[-3, 0, sn_index]
            ebv = obs[-2, 0, sn_index]

            mask = obs[-1, :, sn_index].T.astype(bool)
            muhat_err = 5 / (redshift * jnp.log(10)) * jnp.sqrt(
                jnp.power(redshift_error, 2) + np.power(self.sigma_pec, 2))
            Ds_err = jnp.sqrt(muhat_err * muhat_err + sigma0 * sigma0)
            Ds = numpyro.sample('Ds', dist.Normal(muhat, Ds_err))
            flux = self.get_flux_batch(self.M0, theta, Av, W0, self.W1, eps, Ds, Rv, band_indices, mask, self.J_t, self.hsiao_interp,
                                      weights)

            with numpyro.handlers.mask(mask=mask):
                numpyro.sample(f'obs', dist.Normal(flux, obs[2, :, sn_index].T), obs=obs[1, :, sn_index].T)

    def initial_guess(self, args, reference_model='M20_model'):
        """
        Sets initialisation for training chains, using some global parameter values from previous models.
        W0 and W1 matrices are interpolated to match wavelength knots of new model, and set to zero beyond
        the time range that the reference model is defined for. Note that unlike Stan, in numpyro we cannot set each
        chain's initialisation separately.

        Parameters
        ----------
        reference_model: str, optional
            Previously-trained model to be used to set initialisation, defaults to T21.

        Returns
        -------
        param_init: dict
            Dictionary containing initial values to be used

        """
        # Set hyperparameter initialisations
        built_in_models = next(os.walk(os.path.join(self.__root_dir__, 'model_files')))[1]
        if os.path.exists(reference_model):
            print(f'Using custom model at {reference_model} to initialise chains')
            with open(reference_model, 'r') as file:
                params = yaml.load(file)
        elif reference_model in built_in_models:
            print(f'Loading built-in model {reference_model} to initialise chains')
            with open(os.path.join(self.__root_dir__, 'model_files', reference_model, 'BAYESN.YAML'), 'r') as file:
                params = yaml.load(file)
        else:
            raise ValueError("Invalid initialisation method, please choose either 'median' or 'sample', or choose "
                             "either one of the built-in models or a custom model to base the hyperparmeter "
                             "initialisation on")
        W0_init = params['W0']
        l_knots = params['L_KNOTS']
        tau_knots = params['TAU_KNOTS']
        W1_init = params['W1']
        RV_init, tauA_init = params['RV'], params['TAUA']

        # Interpolate to match new wavelength knots
        W0_init = interp1d(l_knots, W0_init, kind='cubic', axis=0, fill_value=0, bounds_error=False)(self.l_knots)
        W1_init = interp1d(l_knots, W1_init, kind='cubic', axis=0, fill_value=0, bounds_error=False)(self.l_knots)

        # Interpolate to match new time knots
        W0_init = interp1d(tau_knots, W0_init, kind='linear', axis=1, fill_value=0, bounds_error=False)(self.tau_knots)
        W1_init = interp1d(tau_knots, W1_init, kind='linear', axis=1, fill_value=0, bounds_error=False)(self.tau_knots)

        W0_init = W0_init.flatten(order='F')
        W1_init = W1_init.flatten(order='F')

        n_eps = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        sigma0_init = 0.1
        sigmaepsilon_init = 0.1 * np.ones(n_eps)
        L_Omega_init = np.eye(n_eps)

        n_sne = self.data.shape[-1]

        # Prepare initial guesses
        param_init = {}
        tauA_ = tauA_init + np.random.normal(0, 0.01)
        while tauA_ < 0:
            tauA_ = tauA_init + np.random.normal(0, 0.01)
        sigma0_ = sigma0_init + np.random.normal(0, 0.01)
        param_init['W0'] = jnp.array(W0_init + np.random.normal(0, 0.01, W0_init.shape[0]))
        param_init['W1'] = jnp.array(W1_init + np.random.normal(0, 0.01, W1_init.shape[0]))
        if 'poprv' in args['mode'].lower():
            param_init['mu_R'] = jnp.array(3.)
            param_init['sigma_R'] = jnp.array(0.5)
            param_init['RV_tform'] = jnp.array(np.random.uniform(0, 1, self.data.shape[-1]))
        else:
            param_init['RV'] = jnp.array(3.)
        param_init['tauA_tform'] = jnp.arctan(tauA_ / 1.)
        param_init['sigma0_tform'] = jnp.arctan(sigma0_ / 0.1)
        param_init['sigma0'] = jnp.array(sigma0_)
        param_init['theta'] = jnp.array(np.random.normal(0, 1, n_sne))
        param_init['AV'] = jnp.array(np.random.exponential(tauA_, n_sne))
        L_Sigma = jnp.matmul(jnp.diag(sigmaepsilon_init), L_Omega_init)

        param_init['epsilon_tform'] = jnp.matmul(np.linalg.inv(L_Sigma), np.random.normal(0, 1, (n_eps, n_sne)))
        param_init['epsilon'] = np.random.normal(0, 1, (n_sne, n_eps))
        param_init['sigmaepsilon_tform'] = jnp.arctan(
            sigmaepsilon_init + np.random.normal(0, 0.01, sigmaepsilon_init.shape) / 1.)
        param_init['sigmaepsilon'] = sigmaepsilon_init + np.random.normal(0, 0.01, sigmaepsilon_init.shape)
        param_init['L_Omega'] = jnp.array(L_Omega_init)

        param_init['Ds'] = jnp.array(np.random.normal(self.data[-3, 0, :], sigma0_))

        return param_init

    def parse_yaml_input(self, args, cmd_args):
        """
        Method to parse the input yaml file and process data-set

        Parameters
        ----------
        args: dict
            dictionary of arguments to define model based on input yaml file
        cmd_args: dict
            dictionary of command line arguments, which will override yaml file if specified
        -------

        """
        # Command line overrides, if present-----------------------------------
        for arg in vars(cmd_args):
            if arg in ['input', 'filters']:
                continue
            arg_val = getattr(cmd_args, arg)
            if arg_val is not None:
                if arg == 'map':
                    filt_map = np.loadtxt(cmd_args.map, dtype=str)
                    arg_val = {row[0]: row[1] for row in filt_map}
                elif arg == 'systematics_variations':
                    from_cli = {}  # each --systematic is an optional label, then each shift with its values
                    for syst_args in arg_val:
                        label = syst_args[0] if syst_args[0] not in SYSTEMATIC_NAMES else None
                        i = 0 if label is None else 1
                        shifts = {}
                        while i < len(syst_args):
                            shift = syst_args[i]
                            if shift not in SYSTEMATIC_NAMES:
                                raise ValueError(f'Unknown systematic: {shift}')
                            start = i + 1
                            i = start
                            while i < len(syst_args) and syst_args[i] not in SYSTEMATIC_NAMES:
                                i += 1
                            values = syst_args[start:i]
                            if shift in ('mag_shift', 'lam_shift'):
                                if not values or len(values) % 2:
                                    raise ValueError(f'{shift} requires band/offset pairs')
                                shifts.setdefault(shift, []).extend(values)
                            elif shift in shifts:
                                raise ValueError(f'{shift} is repeated in the same --systematic')
                            else:
                                shifts[shift] = values
                        if not shifts:
                            raise ValueError(f'--systematic {" ".join(syst_args)} names no systematic')
                        if 'training' in shifts:
                            if label is not None or len(shifts) > 1:
                                raise ValueError('training is the model training systematic on its own, so it '
                                                 'takes no label and cannot be joined to a shift')
                            if 'training' in from_cli:
                                raise ValueError('training was declared more than once')
                            if len(shifts['training']) > 1:
                                raise ValueError('training accepts at most one realisation number')
                            from_cli['training'] = int(shifts['training'][0]) if shifts['training'] else True
                            continue
                        if label is None and len(shifts) == 1:
                            label, = shifts  # one shift, so it names its own column
                        if label is None:
                            raise ValueError(f'--systematic {" ".join(syst_args)} varies several shifts '
                                             f'together, so it needs a label to name the column')
                        if label in from_cli:
                            raise ValueError(f'{label} is declared by more than one --systematic')
                        from_cli[label] = shifts
                    from_yaml = dict(args.get(arg) or {})  # CLI wins per label, so a base yaml set survives
                    from_yaml.update(from_cli)
                    arg_val = from_yaml
                args[arg] = arg_val

        args.pop('CONFIG', None)
        args.pop('config', None)

        # Set default parameters for some parameters if not specified in input.yaml or command line
        args['num_chains'] = args.get('num_chains', 4)
        args['num_warmup'] = args.get('num_warmup', 500)
        args['num_samples'] = args.get('num_samples', 500)
        args['fit_method'] = args.get('fit_method', 'mcmc')
        args['chain_method'] = args.get('chain_method', 'parallel')
        args['laplace_method'] = args.get('laplace_method', 'lm').lower()
        if args['laplace_method'] not in {'svi', 'lm'}:
            raise ValueError(f"laplace_method must be 'svi' or 'lm', got {args['laplace_method']!r}")
        args['lm_maxiter'] = args.get('lm_maxiter', 30)
        args['lm_lam_init'] = args.get('lm_lam_init', 1.0)
        args['lm_use_linesearch'] = args.get('lm_use_linesearch', True)
        args['num_zltn_iter'] = args.get('num_zltn_iter', 1500)
        args['zltn_lr'] = args.get('zltn_lr', 0.02)
        args['zltn_lr_final'] = args.get('zltn_lr_final', 0.002)
        args['zltn_particles'] = args.get('zltn_particles', 10)
        args['stage2_tmax_prior_std'] = args.get('stage2_tmax_prior_std', 1.0)
        args['batch_size'] = args.get('batch_size', None)
        args['num_nobs_bins'] = args.get('num_nobs_bins', 1)
        args['min_bin_gain'] = args.get('min_bin_gain', 0.05)
        args['systematics'] = bool(args.get('systematics_variations'))  # on iff something is declared
        args['initialisation'] = args.get('initialisation', 'median')
        args['l_knots'] = args.get('l_knots', self.l_knots.tolist())
        args['tau_knots'] = args.get('tau_knots', self.tau_knots.tolist())
        args['map'] = args.get('map', {})
        args['drop_bands'] = args.get('drop_bands', [])
        args['outputdir'] = args.get('outputdir', os.path.join(os.getcwd()))
        args['jobid'] = args.get('jobid', False)
        pdp = args.get('private_data_path', [])
        args['private_data_path'] = [pdp] if isinstance(pdp, str) else pdp
        args['sim_prescale'] = args.get('sim_prescale', 1)
        args['peakmjd_key'] = args.get('peakmjd_key', 'PEAKMJD')
        args['jobsplit'] = args.get('jobsplit')
        args['save_fit_errors'] = args.get('save_fit_errors', False)
        args['lc_cuts'] = args.get('lc_cuts', {})
        args['save_summary'] = args.get('save_summary', False)
        args['sncid_list_file'] = args.get('sncid_list_file')
        args['opt_sncid_list'] = args.get('opt_sncid_list', 0)
        if args['sncid_list_file'] is not None:
            cid_list = pd.read_csv(args['sncid_list_file'], comment='#', sep=r'\s+')
            if cid_list.shape[1] == 1:
                cid_list = pd.read_csv(args['sncid_list_file'], header=None)[0].astype(str).values
            else:
                if 'CID' in cid_list.columns:
                    cid_list = cid_list.CID.values
                elif 'SNID' in cid_list.columns:
                    cid_list = cid_list.SNID.values
            args['sncid_list'] = set(cid_list.astype(str))  # set so membership stays cheap for long lists
        else:
            args['sncid_list'] = None
        if args['opt_sncid_list'] & 1:  # SNANA zeroes every other SN cut so each FITOPT fits one event set
            if args['sncid_list'] is None:
                raise ValueError('opt_sncid_list requests CID-only selection but no sncid_list_file was given')
            args['lc_cuts'], args['sim_prescale'] = {}, 1
        args['error_floor'] = args.get('error_floor', 0.0)
        args['num_lcplot'] = args.get('num_lcplot', 0)
        if args['jobsplit'] is not None:
            args['snana'] = True
        else:
            args['jobsplit'] = [1, 1]
            args['snana'] = False
        args['jobid'] = args['jobsplit'][0]
        args['njobtot'] = args['jobsplit'][1] * args['sim_prescale']

        if not (args['mode'] == 'fitting' and args['snana']):
            try:
                if not os.path.exists(args['outputdir']):
                    os.mkdir(args['outputdir'])
            except FileNotFoundError:
                raise FileNotFoundError('Requested output directory does not exist and could not be created')

        # Check fit method is valid
        args['fit_method'] = args['fit_method'].lower()
        if args['fit_method'].lower() not in ['vi', 'mcmc']:
            raise ValueError(f'Requested fitting method {args["fit_method"]}, must be one of "mcmc" or "vi"')

        if 'training' in args['mode'].lower():
            self.l_knots = device_put(np.array(args['l_knots'], dtype=float))
            if self.magobs_shift_zp_params is not None:
                print(f"Attempting to train a model with a systematic shift to the standard spectra.")
                print(f"This is not allowed presently.")
                quit()
            self._setup_band_weights()
            KD_l = invKD_irr(self.l_knots)
            self.J_l_T = device_put(spline_coeffs_irr(self.model_wave, self.l_knots, KD_l))
            self.tau_knots = device_put(np.array(args['tau_knots'], dtype=float))
            self.KD_t = device_put(invKD_irr(self.tau_knots))
        method = args.get('systematic_method', 'autodiff')
        if args['systematics'] and method not in ('autodiff', 'refit'):
            raise ValueError('systematic_method must be autodiff or refit')
        if args['systematics'] and method == 'refit':
            self._apply_refit_shifts(args)
        self.process_dataset(args)
        t = self.data[0, ...]
        self.hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
        return args

    def _choose_nobs_bins(self, num_nobs_bins, min_gain):
        """
        Bin SNe by their number of observations so each bin is padded only to its own max nobs, cutting padding waste
        in fitting. Bin ceilings are chosen automatically by a partition DP minimising sum(count * max_nobs); bins are
        added only while each extra one reduces that work by at least min_gain (up to num_nobs_bins, capped at the
        number of distinct nobs). Returns a list of (ceiling, original_sn_indices).
        """
        nobs = np.asarray((self.data[-1] > 0).sum(0)).astype(int)  # per-SN real epoch count from the mask row
        u, counts = np.unique(nobs, return_counts=True)  # ascending distinct nobs
        U = len(u)
        K = int(min(max(num_nobs_bins, 1), U))
        cs = np.cumsum(counts)
        cshift = np.concatenate([[0], cs[:-1]])
        dp = np.full((K + 1, U + 1), np.inf)
        cut = np.zeros((K + 1, U + 1), dtype=int)
        dp[0, 0] = 0
        for m in range(1, K + 1):
            for j in range(m, U + 1):
                s = np.arange(m - 1, j)
                vals = dp[m - 1, s] + (cs[j - 1] - cshift[s]) * u[j - 1]  # bin cost = count * bin max nobs
                b = int(np.argmin(vals))
                dp[m, j] = vals[b]
                cut[m, j] = s[b]
        n_bins = 1
        for k in range(2, K + 1):
            if dp[k - 1, U] > 0 and (dp[k - 1, U] - dp[k, U]) / dp[k - 1, U] >= min_gain:
                n_bins = k
            else:
                break
        ceilings = []
        j, m = U, n_bins
        while m > 0:
            ceilings.append(int(u[j - 1]))
            j = cut[m, j]
            m -= 1
        ceilings = sorted(ceilings)
        bin_of = np.searchsorted(np.array(ceilings), nobs, side='left')
        bins = [(ceilings[b], np.where(bin_of == b)[0]) for b in range(n_bins)]
        if n_bins > 1:
            print(f'Binning light curves into {n_bins} nobs bins, ceilings {ceilings}')
        return bins

    def _fit_in_nobs_bins(self, batched_map, args):
        """
        Fit each nobs bin at its own number of observations and scatter per-SN results back into a full-length output
        in original SN order, so nothing downstream sees a reordering. Shared by the MCMC and VI fitting paths;
        batched_map is the vmapped per-SN fit. With num_nobs_bins=1 this reduces to a single pass over all SNe.
        """
        n_sne = self.data.shape[-1]
        band_wts = self.band_weights_shift if self._lam_shift is not None else self.band_weights  # shift path needs raw transmission
        bs_cfg = args['batch_size']
        bins = self._choose_nobs_bins(args['num_nobs_bins'], args['min_bin_gain'])
        items = []
        for ceiling, idx in bins:
            bs = len(idx) if bs_cfg is None else min(bs_cfg, len(idx))
            for lo in range(0, len(idx), bs):
                items.append((ceiling, idx[lo:lo + bs], bs))
        samples = None
        for ceiling, batch_idx, bs in tqdm(items, desc='fit batches', disable=len(items) == 1):
            n_real = len(batch_idx)
            if n_real == bs:
                contiguous = ceiling == self.data.shape[1] and n_real == int(batch_idx[-1] - batch_idx[0]) + 1
                if contiguous:  # single-bin default: keep a zero-copy view of self.data
                    lo, hi = int(batch_idx[0]), int(batch_idx[-1]) + 1
                    batch_data, batch_weights, batch_mw_ext = self.data[..., lo:hi], band_wts[lo:hi], self.mw_ext[lo:hi]
                else:
                    batch_data, batch_weights, batch_mw_ext = self.data[:, :ceiling, batch_idx], band_wts[batch_idx], self.mw_ext[batch_idx]
            else:
                # Pad final batch by replicating the bin's first SN; padded outputs discarded.
                batch_data = np.empty((self.data.shape[0], ceiling, bs), dtype=self.data.dtype)
                batch_weights = np.empty((bs, *band_wts.shape[1:]), dtype=band_wts.dtype)
                batch_mw_ext = np.empty((bs, *self.mw_ext.shape[1:]), dtype=self.mw_ext.dtype)
                batch_data[:, :, :n_real] = self.data[:, :ceiling, batch_idx]
                batch_data[:, :, n_real:] = self.data[:, :ceiling, batch_idx[0:1]]
                batch_weights[:n_real] = band_wts[batch_idx]
                batch_weights[n_real:] = band_wts[batch_idx[0:1]]
                batch_mw_ext[:n_real] = self.mw_ext[batch_idx]
                batch_mw_ext[n_real:] = self.mw_ext[batch_idx[0:1]]
            chunk = batched_map(batch_data, batch_weights, batch_mw_ext)
            batch = {k: np.asarray(v)[:n_real] for k, v in chunk.items() if k != '_auto_latent'}
            if samples is None:  # size the full-length output once, from the first batch
                samples = {k: np.empty((n_sne, *v.shape[1:]), dtype=v.dtype) for k, v in batch.items()}
            for k, v in batch.items():
                samples[k][batch_idx] = v
        return samples

    @staticmethod
    def _align_shifts(vals, align):
        # reorder per-training-band shift values into this fit's band order; 0 where a band has no match (align<0)
        return jnp.where(align >= 0, vals[align], 0.0)

    def _systematic_shifts(self, variations):
        systematics = {}
        for label, value in variations.items():
            if label == 'training':
                continue
            if not isinstance(value, dict):
                value = {label: value}
            shifts = {}
            for shift, v in value.items():
                vals = v if isinstance(v, (list, tuple)) else [v]
                if shift in ('mag_shift', 'lam_shift'):
                    if not vals or len(vals) % 2:
                        raise ValueError(f'{shift} requires band/offset pairs')
                    for band, offset in zip(vals[::2], vals[1::2]):
                        if band not in self.band_dict:
                            raise ValueError(f'{shift}: unknown band {band}')
                        if (shift, band) in shifts:
                            raise ValueError(f'{shift} is repeated for {band} in {label}')
                        shifts[shift, band] = float(offset)
                elif shift == 'magobs_shift_zp_params' and len(vals) == 3:
                    shifts[shift] = tuple(map(float, vals))
                elif shift in SYSTEMATIC_NOMINAL and len(vals) == 1:
                    shifts[shift] = float(vals[0])
                else:
                    raise ValueError(f'Invalid systematic {shift}: {vals}')
            systematics[label] = shifts
        return systematics

    def _apply_refit_shifts(self, args):
        variations = args['systematics_variations']
        systematics = self._systematic_shifts(variations)
        mag_shifts, lam_shifts = {}, {}
        if 'training' in variations:
            realisation = variations['training']
            if type(realisation) is not int or realisation < 1:
                raise ValueError('A training refit requires a positive realisation number')
            with np.load(os.path.join(self.model_dir, 'systematics.npz')) as f:
                draws = f['training_draws']
                if realisation > len(draws):
                    raise ValueError(f'Training realisation {realisation} exceeds the {len(draws)} available draws')
                index = int(np.random.default_rng(0).permutation(len(draws))[realisation - 1])
                row = draws[index]
                params = {key: row[lo:hi] for key, (lo, hi) in zip(f['layout_names'], f['layout_bounds'])}
                bands = f['band_shift_names']
            args['training_realisation'] = realisation
            args['training_draw_index'] = index
            print(f'Training realisation {realisation}: draw index {index}')
            self.W0 = jnp.array(params['W0'].reshape(self.W0.shape, order='F'))
            self.W1 = jnp.array(params['W1'].reshape(self.W1.shape, order='F'))
            self.L_Sigma = jnp.zeros_like(self.L_Sigma).at[np.tril_indices(len(self.L_Sigma))].set(params['L_Sigma'])
            self.sigma0, self.tauA = params['sigma0'][0], params['tauA'][0]
            if self.model_type == 'pop_RV':
                self.mu_R, self.sigma_R = params['mu_R'][0], params['sigma_R'][0]
            else:
                self.RV = params['RV'][0]
            mag_shifts = dict(zip(bands, params['mag_shift']))
            lam_shifts = dict(zip(bands, params['lam_shift']))

        applied = set()
        for shifts in systematics.values():
            for key, value in shifts.items():
                if key in applied or args.get(key) is not None:
                    raise ValueError(f'Duplicate refit shift: {key}')
                applied.add(key)
                if isinstance(key, tuple):
                    shift, band = key
                    offsets = mag_shifts if shift == 'mag_shift' else lam_shifts
                    offsets[band] = offsets.get(band, 0.) + value
                elif key == 'magobs_shift_zp_params':
                    self.magobs_shift_zp_params = value
                elif key == 'mw_rv_shift':
                    self.RV_MW += value
                else:
                    args[key] = value
        if mag_shifts or lam_shifts or 'magobs_shift_zp_params' in applied:
            self._setup_band_weights(mag_shifts, lam_shifts)

    def _setup_autodiff(self, args):
        variations = args['systematics_variations']
        systematics = self._systematic_shifts(variations)
        include_training = variations.get('training', False)
        if not isinstance(include_training, bool):
            raise ValueError('Autodiff expects a boolean for training; use refit for a realisation number')

        if args['fit_method'] != 'vi' or args['laplace_method'] != 'lm':
            raise ValueError('Autodiff systematics requires fit_method=vi and laplace_method=lm')
        shift_rows = {}  # distinct shifts, in order; the value is that shift's row of param_sigmas
        for shifts in systematics.values():
            for shift in shifts:
                if shift in shift_rows:
                    print(f'WARNING: {shift} is declared under more than one label, so its variance is '
                          f'counted once per label; declare it under one label unless intended')
                else:
                    shift_rows[shift] = len(shift_rows)

        syst = load_training_systematics(self.model_dir)
        name_to_pos = {n: i for i, n in enumerate(syst['band_shift_names'])}
        fit_band_names = [self.inv_band_dict[int(b)] for b in self.used_band_inds]
        syst['fit_align'] = np.array([name_to_pos.get(nm, -1) for nm in fit_band_names])
        al = jnp.asarray(syst['fit_align'])
        for shift in shift_rows:  # the MC options perturb the data these differentiate about
            if shift == 'magobs_shift_zp_params':
                mc_set = self.magobs_shift_zp_params is not None  # a constructor arg, not an args key
            else:
                mc_set = args.get(shift) is not None
            if mc_set:
                raise ValueError(f'{shift} is set as a data perturbation and also declared as a '
                                 f'systematic, which would propagate it about the perturbed baseline. '
                                 f'Use one or the other.')

        lo, hi = syst['layout']['lam_shift']
        mlo, mhi = syst['layout']['mag_shift']
        syst['training_mean'] = np.array(syst['training_mean'], dtype=float)
        if not include_training:  # linearised at training_mean, so zero it there, not just the attributes
            syst['training_mean'][lo:hi] = 0.0
            syst['training_mean'][mlo:mhi] = 0.0
        self._lam_shift = self._align_shifts(jnp.asarray(syst['training_mean'][lo:hi]), al)
        self._mag_shift = self._align_shifts(jnp.asarray(syst['training_mean'][mlo:mhi]), al)

        print('=' * 78)
        print(f'SYSTEMATICS PROPAGATION ON ({self.model_dir})')
        if include_training:
            print('Applying training MEAN calibration offsets -> central distances differ from a shifts-off fit:')
            for i, nm in enumerate(fit_band_names):
                if syst['fit_align'][i] >= 0:
                    print(f'  {nm:20s} lam_shift = {float(self._lam_shift[i]):+8.3f} AA    '
                          f'mag_shift = {float(self._mag_shift[i]):+.4f}')
        else:
            print('Training mean calibration offsets NOT applied (training not declared)')
        n_sn = self.data.shape[-1]
        self.mw_dA_dRV = np.zeros((n_sn, 1))  # broadcastable no-ops unless the shift is declared
        self.dbw_dz = np.zeros((n_sn, 1, 1))
        self.dmw_dz = np.zeros((n_sn, 1))
        if 'mw_rv_shift' in shift_rows:
            # dA/dR_V; F99 is not differentiable in jax, and a first-order treatment matches recomputing
            # the law to 0.1% even at dR_V = 1. Only the sensitivity reads it.
            h = 0.01
            all_lam = (self.model_wave[None, :] * (1 + np.asarray(self.data[-5, 0, :])[:, None])).flatten(order='F')
            A_lam = lambda rv: (extinction.fitzpatrick99(all_lam, 1, rv).reshape(
                self.mw_ext.shape, order='F') * rv * np.asarray(self.mw_ebv)[:, None])
            self.mw_dA_dRV = (A_lam(self.RV_MW + h) - A_lam(self.RV_MW - h)) / (2 * h)
        if 'redshift_final_shift' in shift_rows:
            # band weights and MW extinction are resampled from z at setup, so a redshift shift needs
            # their z-derivatives; same first-order treatment as dA/dR_V
            hz = 1e-4
            z0, ebv0 = np.asarray(self.data[-5, 0, :]), np.asarray(self.mw_ebv)
            keep = self.band_weights, self.band_weights_shift, self.mw_ext, self.mw_ebv

            def at_z(zz):
                self._calculate_band_weights(zz, ebv0)
                return np.asarray(self.band_weights_shift), np.asarray(self.mw_ext)

            bw_p, mw_p = at_z(z0 + hz)
            bw_m, mw_m = at_z(z0 - hz)
            self.band_weights, self.band_weights_shift, self.mw_ext, self.mw_ebv = keep
            self.dbw_dz = (bw_p - bw_m) / (2 * hz)
            self.dmw_dz = (mw_p - mw_m) / (2 * hz)

        n_model_params, n_train = syst['param_sigmas'].shape
        labels = list(systematics)
        syst['magobs_params'] = None

        block = np.zeros((len(shift_rows), len(labels)))  # declared shifts are independent of the training posterior
        for j, label in enumerate(labels):
            for shift, value in systematics[label].items():
                if shift == 'magobs_shift_zp_params':
                    if syst['magobs_params'] is not None:
                        raise ValueError(f'{shift} must be declared under one label only, because it has a '
                                         f'single amplitude on one stored coefficient vector')
                    syst['magobs_params'] = value
                    offset = 1.0
                elif isinstance(shift, tuple):
                    offset = value
                else:
                    offset = value - SYSTEMATIC_NOMINAL[shift]
                block[shift_rows[shift], j] = offset
            print(f'  {label:20s} ' + ', '.join(f'{k} {v}' for k, v in systematics[label].items()))

        syst['param_sigmas'] = np.pad(syst['param_sigmas'], ((0, len(shift_rows)), (0, len(labels))))
        syst['param_sigmas'][n_model_params:, n_train:] = block
        syst['training_mean'] = np.pad(syst['training_mean'], (0, len(shift_rows)))  # shift rows are offsets
        syst['band_rows'] = []
        for shift, i in shift_rows.items():
            row = n_model_params + i
            if isinstance(shift, tuple):
                name, band = shift
                if band in fit_band_names:
                    syst['band_rows'].append((name, fit_band_names.index(band), row))
            else:
                syst['layout'][shift] = (row, row + 1)
        if include_training:
            syst['col_labels'] = ['training'] * n_train + labels
            print(f'  {"training":20s} {n_train} posterior axes')
        else:  # rows are kept: training_mean/layout/unflatten still need them, those rows are simply zero
            syst['param_sigmas'] = syst['param_sigmas'][:, n_train:]
            syst['col_labels'] = labels
            print(f'  {"training":20s} EXCLUDED')
        if syst['param_sigmas'].shape[1] == 0:
            raise ValueError('systematics is on but nothing is declared to propagate - declare a '
                             'systematic, or training: true for the model training posterior')
        print('=' * 78)
        return syst

    def _systematic_dmu(self, zmode):
        """
        Propagate the training posterior to a per-SN distance systematic covariance, using this fit's own
        outputs - no refitting. Per SN the sensitivity is implicit-differentiated through the posterior mode,
        in the unconstrained space where the mode is interior and the Hessian positive-definite (in
        constrained space AV's exponential prior puts the mode on the AV>=0 boundary and no PD Hessian
        exists). zmode holds each SN's LM MAP from the fit, which a few damped-Newton steps on the potential
        energy polish to stationarity; then
        dmu_dparams = dmu_dparams|expl - a . d(grad_z pot)/dparams with a = H^-1 d mu/dz. Returns
        dmu_dparams @ param_sigmas, one row per SN, whose column j is that SN's Delta-mu under variation j.
        C_sys is delta_mu @ delta_mu.T; because the rows are per-SN, jobs fitting different SNe can be merged
        by stacking theirs, recovering the cross-job blocks that a per-job C_sys cannot.
        """
        syst = self._syst
        training_mean = jnp.asarray(syst['training_mean'])
        param_sigmas = np.asarray(syst['param_sigmas'])
        layout = syst['layout']
        align = jnp.asarray(syst['fit_align'])
        L, T = self.l_knots.shape[0], self.tau_knots.shape[0]
        n_eps = (L - 2) * T
        tril = jnp.tril_indices(n_eps)
        muhat_err = 5.0
        pop = self.model_type == 'pop_RV'

        def unflatten(param_vector):  # flat parameters -> model inputs (W-matrices order='F', shifts in fit-band order)
            d = {}
            a, b = layout['W0']
            d['W0'] = param_vector[a:b].reshape((L, T), order='F')
            a, b = layout['W1']
            d['W1'] = param_vector[a:b].reshape((L, T), order='F')
            a, b = layout['L_Sigma']
            d['L_Sigma'] = jnp.zeros((n_eps, n_eps)).at[tril].set(param_vector[a:b])
            d['sigma0'] = param_vector[layout['sigma0'][0]]
            d['tauA'] = param_vector[layout['tauA'][0]]
            if 'RV' in layout:
                d['RV'] = param_vector[layout['RV'][0]]
            if 'mu_R' in layout:
                d['mu_R'] = param_vector[layout['mu_R'][0]]
                d['sigma_R'] = param_vector[layout['sigma_R'][0]]
            a, b = layout['lam_shift']
            d['lam_shift'] = self._align_shifts(param_vector[a:b], align)
            a, b = layout['mag_shift']
            d['mag_shift'] = self._align_shifts(param_vector[a:b], align)
            for shift, band_index, row in syst['band_rows']:
                d[shift] = d[shift].at[band_index].add(param_vector[row])
            if syst['magobs_params'] is not None:
                p0, p1, p2 = syst['magobs_params']
                dm = p0 + p1 * self.zp_moments[:, 0] + p2 * self.zp_moments[:, 1]
                row = layout['magobs_shift_zp_params'][0]
                d['mag_shift'] = d['mag_shift'] - param_vector[row] * dm
            for name, nominal in SYSTEMATIC_NOMINAL.items():
                if name in layout:
                    d[name] = nominal + param_vector[layout[name][0]]
            return d

        # one fixed key order drives both the flat vector and the unflattening back to sample sites
        lat = ['AV', 'theta', 'tmax'] + (['RV_tform'] if pop else []) + ['eps_tform', 'Ds']
        shapes = {k: (1, n_eps) if k == 'eps_tform' else (1,) for k in lat}
        sizes = {k: int(np.prod(shapes[k])) for k in lat}
        slc, off = {}, 0
        for k in lat:
            slc[k] = (off, off + sizes[k])
            off += sizes[k]
        ds_idx = slc['Ds'][0]
        z0 = jnp.asarray(np.concatenate([np.asarray(zmode[k]).reshape(len(self.sn_list), -1) for k in lat], axis=1))

        def to_dict(zf):  # flat unconstrained vector -> model sample-site shapes (plate size 1)
            return {k: zf[lo:hi].reshape(shapes[k]) for k, (lo, hi) in slc.items()}

        def sens_one(zf, data_sn, w_sn, mw_sn, ebv_sn, dA_sn, dbw_sn, dmw_sn):
            margs = (data_sn[..., None], w_sn[None, ...], mw_sn[None, ...], ebv_sn[None], dA_sn[None, ...],
                     dbw_sn[None, ...], dmw_sn[None, ...])
            muhat = data_sn[-3, 0]
            def pot(z, param_vector):  # unconstrained potential energy, including the bijector log-dets
                model = lambda o, wt, mx, me, da, db, dm, **kw: self.fit_model_vi(
                    o, wt, mx, me, da, db, dm, params=unflatten(param_vector), **kw)
                return potential_energy(model, margs, {}, to_dict(z))
            def mu_report(z, param_vector):  # reported distance = sigma0-shrunk Ds (must match postprocess)
                s0 = param_vector[layout['sigma0'][0]]
                return (z[ds_idx] * muhat_err ** 2 + muhat * s0 ** 2) / (muhat_err ** 2 + s0 ** 2)
            # polish the LM MAP to stationarity; fixed step count and where-based damping so this vmaps
            def newton(carry, _):
                z, f, lam = carry
                g = jax.grad(lambda zz: pot(zz, training_mean))(z)
                H = jax.hessian(lambda zz: pot(zz, training_mean))(z)
                zn = z - jnp.linalg.solve(H + lam * jnp.eye(H.shape[0]), g)
                fn = pot(zn, training_mean)
                ok = jnp.isfinite(fn) & (fn <= f)
                return (jnp.where(ok, zn, z), jnp.where(ok, fn, f), jnp.where(ok, lam / 3, lam * 4)), None
            (zf, _, _), _ = jax.lax.scan(newton, (zf, pot(zf, training_mean), 1.0), None, length=3)
            H = jax.hessian(lambda z: pot(z, training_mean))(zf)
            a = jnp.linalg.solve(H, jax.grad(lambda z: mu_report(z, training_mean))(zf))
            adj = jax.grad(lambda param_vector: a @ jax.grad(lambda z: pot(z, param_vector))(zf))(training_mean)
            dmu_expl = jax.grad(lambda param_vector: mu_report(zf, param_vector))(training_mean)
            # the sensitivity assumes a stationary mode, so report the residual gradient alongside it
            grad_norm = jnp.linalg.norm(jax.grad(lambda z: pot(z, training_mean))(zf))
            return dmu_expl - adj, jnp.linalg.eigvalsh(H).min(), grad_norm

        dmu_dparams, min_eig, grad_norm = jax.vmap(sens_one, in_axes=(0, 2, 0, 0, 0, 0, 0, 0))(
            z0, self.data, self.band_weights_shift, self.mw_ext, self.mw_ebv, self.mw_dA_dRV,
            self.dbw_dz, self.dmw_dz)
        dmu_dparams, min_eig, grad_norm = np.asarray(dmu_dparams), np.asarray(min_eig), np.asarray(grad_norm)
        bad = np.where(min_eig <= 0)[0]
        if bad.size:  # fires on badly-fit objects such as CC contaminants, whose large residuals make H indefinite
            print(f'WARNING: non-positive-definite Hessian for {bad.size} SN(s), their systematics are unreliable: '
                  f'{[self.sn_list[i] for i in bad]}')
        # |grad| does not by itself flag a bad sensitivity - it is also large at the floor/ceil kinks in the
        # Hsiao phase interpolation, where C_sys is fine - so report it rather than thresholding on it
        print(f'Mode polish: max |grad| = {grad_norm.max():.2e}, min Hessian eigenvalue = {min_eig.min():.2e}')
        return dmu_dparams @ param_sigmas  # per-SN rows, so rows from separate jobs concatenate

    def run(self, args, cmd_args):
        """
        Main method to run BayeSN. Can be used for either model training, fitting or dust inference with fixed
        population SN parameters, depending on input yaml file.

        Parameters
        ----------
        args: dict
            dictionary of arguments to define model based on input yaml file
        cmd_args: dict
            dictionary of command line arguments, which will override yaml file if specified
        -------

        """
        args = self.parse_yaml_input(args, cmd_args)

        self._syst = None
        if args['systematics'] and args.get('systematic_method', 'autodiff') == 'autodiff':
            self._syst = self._setup_autodiff(args)

        # Set up initialisation for HMC chains
        # -------------------------
        if args['initialisation'] == 'T21':
            init_strategy = init_to_value(values=self.initial_guess(args, reference_model='T21'))

        elif args['initialisation'] == 'median':
            init_strategy = init_to_median()
        elif args['initialisation'] == 'sample':
            init_strategy = init_to_sample()
        else:
            init_strategy = init_to_value(values=self.initial_guess(args, reference_model=args['initialisation']))

        if args['mode'].lower() == 'fitting' and args['fit_method'] == 'vi' \
                and args['laplace_method'] == 'lm':
            self._lm_model_info = initialize_model(
                PRNGKey(0), self.fit_model_noeps,
                init_strategy=init_strategy, dynamic_args=True,
                model_args=(self.data[..., 0:1], self.band_weights[0:1, ...], self.mw_ext[0:1, ...]),
            )
            self._vi_model_info = initialize_model(
                PRNGKey(0), self.fit_model_vi,
                init_strategy=init_strategy, dynamic_args=True,
                model_args=(self.data[..., 0:1], self.band_weights[0:1, ...], self.mw_ext[0:1, ...]),
            )

        print(f'Preprocessing time: {time.time() - self.start_time:.2f} seconds')
        print(f'self.data shape: {self.data.shape} dtype: {self.data.dtype} '
              f'size: {self.data.nbytes / 1024**2:.1f} MiB')
        print(f'self.band_weights shape: {self.band_weights.shape} dtype: {self.band_weights.dtype} '
              f'size: {self.band_weights.nbytes / 1024**2:.1f} MiB')
        print(f'Current mode: {args["mode"]}')
        print('Running...')

        if args['mode'].lower() == 'training_globalrv':
            nuts_kernel = NUTS(self.train_model_globalRV, adapt_step_size=True, target_accept_prob=0.8,
                               init_strategy=init_strategy,
                               dense_mass=False, find_heuristic_step_size=False, regularize_mass_matrix=False,
                               step_size=0.1)
        elif args['mode'].lower() == 'training_poprv':
            nuts_kernel = NUTS(self.train_model_popRV, adapt_step_size=True, target_accept_prob=0.8,
                               init_strategy=init_strategy,
                               dense_mass=False, find_heuristic_step_size=False, regularize_mass_matrix=False,
                               step_size=0.1)
        elif args['mode'].lower() == 'dust':
            nuts_kernel = NUTS(self.dust_model, adapt_step_size=True, target_accept_prob=0.8,
                               init_strategy=init_strategy,
                               dense_mass=False, find_heuristic_step_size=False, regularize_mass_matrix=False,
                               step_size=0.1)
        elif args['mode'].lower() == 'dust_split_sed':
            nuts_kernel = NUTS(self.dust_model_split_sed, adapt_step_size=True, target_accept_prob=0.8,
                               init_strategy=init_strategy,
                               dense_mass=False, find_heuristic_step_size=False, regularize_mass_matrix=False,
                               step_size=0.1)
        elif args['mode'].lower() == 'dust_split_mag':
            nuts_kernel = NUTS(self.dust_model_split_mag, adapt_step_size=True, target_accept_prob=0.8,
                               init_strategy=init_strategy,
                               dense_mass=False, find_heuristic_step_size=False, regularize_mass_matrix=False,
                               step_size=0.1)
        elif args['mode'].lower() == 'dust_redshift':
            nuts_kernel = NUTS(self.dust_redshift_model, adapt_step_size=True, target_accept_prob=0.8,
                               init_strategy=init_strategy,
                               dense_mass=False, find_heuristic_step_size=False, regularize_mass_matrix=False,
                               step_size=0.1)
        elif args['mode'].lower() == 'fitting':
            if self.model_type == 'pop_RV':
                nuts_kernel = NUTS(self.fit_model_popRV, adapt_step_size=True, init_strategy=init_strategy,
                                   max_tree_depth=10)
            elif self.model_type == 'fixed_RV':
                nuts_kernel = NUTS(self.fit_model_globalRV, adapt_step_size=True, init_strategy=init_strategy,
                                   max_tree_depth=10)
        else:
            raise ValueError("Invalid mode, must select one of 'training_globalRV', 'training_popRV', 'fitting',"
                             "'dust', 'dust_split_mag', 'dust_split_sed' or 'dust_redshift'")

        # self.data, self.band_weights = self.data[..., 1:2], self.band_weights[1:2, ...]

        if args['mode'].lower() == 'fitting' and args['fit_method'] == 'mcmc':  # Use vmap to vectorise over individual fitting jobs
            def fit_vmap_mcmc(data, weights, mw_ext):
                """
                Short function-in-a-function just to allow you to do a vectorised map over multiple objects on a single
                device

                Parameters
                ----------
                obs: array-like
                    Data to fit, from output of process_dataset
                weights: array-like
                    Band-weights to calculate photometry

                Returns
                -------

                sample_dict: dict
                    Samples and other information from MCMC fit

                """
                rng_key = PRNGKey(0)
                mcmc = MCMC(nuts_kernel, num_samples=args['num_samples'], num_warmup=args['num_warmup'],
                            num_chains=args['num_chains'], chain_method=args['chain_method'], progress_bar=False)
                mcmc.run(rng_key, data[..., None], weights[None, ...])
                return {**mcmc.get_samples(group_by_chain=True), **mcmc.get_extra_fields(group_by_chain=True)}

            start = timeit.default_timer()
            samples = self._fit_in_nobs_bins(jax.vmap(fit_vmap_mcmc, in_axes=(2, 0, 0)), args)
            expand_dim = False
            for key, val in samples.items():
                val = np.squeeze(val)
                if len(val.shape) == 2:  # In case fitting only one object
                    expand_dim = True
                if expand_dim:
                    val = val[None, ...]
                if len(val.shape) == 4:
                    samples[key] = val.transpose(1, 2, 3, 0)
                else:
                    samples[key] = val.transpose(1, 2, 0)
            end = timeit.default_timer()
        elif args['mode'].lower() == 'fitting' and args['fit_method'] == 'vi':
            def fit_vmap_vi(data, weights, mw_ext):
                """
                Short function-in-a-function just to allow you to do a vectorised map over multiple objects on a single
                device

                Parameters
                ----------
                obs: array-like
                    Data to fit, from output of process_dataset
                weights: array-like
                    Band-weights to calculate photometry

                Returns
                -------

                sample_dict: dict
                    Samples and other information from MCMC fit

                """
                model = self.fit_model_noeps
                sample_locs = ['AV', 'theta', 'tmax', 'eps_tform', 'Ds']
                if self.model_type == 'pop_RV':  # per-SN RV is an extra latent in pop-RV
                    sample_locs = sample_locs + ['RV_tform']

                warm_scale_tril = None
                if args['laplace_method'] == 'lm':
                    model_args = (data[..., None], weights[None, ...], mw_ext[None, ...])
                    # Stage 1: Gauss-Newton LM MAP for (AV, theta, tmax, Ds) under the Exponential prior
                    mi = self._lm_model_info
                    post_fn_noeps = mi.postprocess_fn(*model_args)
                    predict_fn_noeps = lambda z: _predict(self.fit_model_noeps, model_args, {}, z)
                    prior_pot_fn_noeps = lambda z: _prior_pot(self.fit_model_noeps, model_args, {}, z)
                    # Per-SN init: prior medians for AV/theta/tmax, this SN's muhat for Ds
                    z_template_s1 = {
                        'AV': jnp.array([jnp.log(self.tauA * jnp.log(2.0))]),
                        'Ds': data[-3, 0:1],
                        'theta': jnp.array([0.0]),
                        'tmax': jnp.array([0.0]),
                    }
                    if self.model_type == 'pop_RV':  # unconstrained 0 -> RV_tform 0.5 (population median)
                        z_template_s1['RV_tform'] = jnp.array([0.0])
                    noeps_median, _, z_unc_noeps = run_lm_laplace_gn(
                        predict_fn_noeps, prior_pot_fn_noeps, post_fn_noeps, z_template_s1,
                        maxiter=args['lm_maxiter'],
                        lam_init=args['lm_lam_init'],
                        use_linesearch=args['lm_use_linesearch'],
                    )
                    # Stage 2: Gauss-Newton LM on the full VI model, warm-started from the Stage 1 MAP
                    vi_mi = self._vi_model_info
                    post_fn_vi = vi_mi.postprocess_fn(*model_args)
                    predict_fn = lambda z: _predict(self.fit_model_vi, model_args, {}, z)
                    prior_pot_fn = lambda z: _prior_pot(self.fit_model_vi, model_args, {}, z)
                    z_start_vi = {**vi_mi.param_info.z, **z_unc_noeps,
                                  'AV': noeps_median['AV']}
                    z_start_vi['eps_tform'] = jnp.zeros_like(z_start_vi['eps_tform'])
                    if args['stage2_tmax_prior_std'] is not None:
                        tmax_anchor = z_unc_noeps['tmax']
                        tmax_var = args['stage2_tmax_prior_std'] ** 2
                        def prior_pot_anchored(z):
                            delta = z['tmax'] - tmax_anchor
                            return prior_pot_fn(z) + 0.5 * jnp.sum(delta * delta) / tmax_var
                    else:
                        prior_pot_anchored = prior_pot_fn
                    laplace_median, _, z_unc_vi = run_lm_laplace_gn(
                        predict_fn, prior_pot_anchored, post_fn_vi, z_start_vi,
                        maxiter=args['lm_maxiter'],
                        lam_init=args['lm_lam_init'],
                        use_linesearch=args['lm_use_linesearch'],
                    )
                    warm_scale_tril = compute_gn_scale_tril(
                        predict_fn, prior_pot_anchored, z_unc_vi)
                else:
                    optimizer = Adam(0.01)
                    laplace_guide = AutoLaplaceApproximation(model, init_loc_fn=init_strategy)
                    svi = SVI(model, laplace_guide, optimizer, loss=Trace_ELBO(5))
                    svi_result = svi.run(PRNGKey(123), 15000, data[..., None], weights[None, ...], mw_ext[None, ...], progress_bar=False)
                    params, losses = svi_result.params, svi_result.losses
                    laplace_median = laplace_guide.median(params)

                # Initialise the ZLTN guide loc from the Laplace MAP
                new_init_dict = {k: jnp.array([laplace_median[k][0]]) for k in sample_locs if k in laplace_median}
                if 'eps_tform' not in new_init_dict:
                    new_init_dict['eps_tform'] = jnp.zeros((1, (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]))
                model = self.fit_model_vi
                zltn_guide = AutoMultiZLTNGuide(model, init_loc_fn=init_to_value(values=new_init_dict),
                                                init_scale_tril=warm_scale_tril)

                if args['zltn_lr_final'] == args['zltn_lr']:
                    step_size = args['zltn_lr']
                else:
                    decay_base = (args['zltn_lr_final'] / args['zltn_lr']) ** (1.0 / args['num_zltn_iter'])
                    step_size = lambda t: args['zltn_lr'] * decay_base ** t
                svi = SVI(model, zltn_guide, Adam(step_size), Trace_ELBO(args['zltn_particles']))
                svi_result = svi.run(PRNGKey(123), args['num_zltn_iter'], data[..., None], weights[None, ...],
                                     mw_ext[None, ...], progress_bar=False)
                params, losses = svi_result.params, svi_result.losses
                predictive = Predictive(zltn_guide, params=params, num_samples=4 * args['num_samples'])
                samples = predictive(PRNGKey(123), data=None)
                samples['eps'] = jnp.matmul(self.L_Sigma[None, ...], samples['eps_tform'].transpose(0, 2, 1))
                # samples['losses'] = losses
                if self._syst is not None:  # LM MAP, warm-starts the mode-based sensitivity later
                    samples.update({f'zmode_{k}': v for k, v in z_unc_vi.items()})
                return {**samples}

            start = timeit.default_timer()
            samples = self._fit_in_nobs_bins(jax.vmap(fit_vmap_vi, in_axes=(2, 0, 0)), args)
            expand_dim = False
            for key, val in samples.items():
                if key.startswith('zmode_'):  # per-SN LM MAP, not posterior draws
                    continue
                val = np.squeeze(val)
                if len(val.shape) == 1:  # In case fitting only one object
                    expand_dim = True
                if expand_dim:
                    val = val[None, ...]
                if len(val.shape) == 3:
                    samples[key] = val.transpose(1, 2, 0)
                else:
                    samples[key] = val.transpose()
                samples[key] = samples[key].reshape(4, args['num_samples'], *samples[key].shape[1:])
            end = timeit.default_timer()
        else:
            mcmc = MCMC(nuts_kernel, num_samples=args['num_samples'], num_warmup=args['num_warmup'],
                    num_chains=args['num_chains'],
                    chain_method=args['chain_method'])
            rng = PRNGKey(0)
            start = timeit.default_timer()

            mcmc.run(rng, self.data, self.band_weights, extra_fields=('potential_energy',))
            end = timeit.default_timer()
            mcmc.print_summary()
            samples = mcmc.get_samples(group_by_chain=True)
        print(f'Total inference runtime: {end - start:.2f} seconds')
        if self._syst is not None:  # propagate training-posterior systematics from this fit's VI outputs, and save
            zmode = {k[6:]: samples.pop(k) for k in list(samples) if k.startswith('zmode_')}
            delta_mu = self._systematic_dmu(zmode)
            written = []
            if args.get('textfile_prefix'):
                write_systematics(os.path.join(args['outputdir'], args['textfile_prefix']), delta_mu,
                                  self.sn_list, self._syst['col_labels'], 'txt')
                written.append(f'{args["textfile_prefix"]}.SYST.TEXT')
            if args.get('npzfile_prefix'):
                write_systematics(os.path.join(args['outputdir'], args['npzfile_prefix']), delta_mu,
                                  self.sn_list, self._syst['col_labels'], 'npz')
                written.append(f'{args["npzfile_prefix"]}.SYST.NPZ')
            if written:
                print(f'Systematics: per-SN Delta-mu over {delta_mu.shape[1]} columns written to '
                      f'{", ".join(written)}; merge splits with SNANA, '
                      f'then construct covariance with --make_covariance')
        self.postprocess(samples, args)

    def fit_from_file(self, path, filt_map={}, peak_mjd_key='SEARCH_PEAKMJD', print_summary=True, file_prefix=None,
                      drop_bands=[], fix_tmax=False, fix_theta=False, fix_AV=False, RV=False, mu_R=False, sigma_R=False,
                      mag=False):
        """
        Method to fit light curve contained in SNANA-format text file using BayeSN model

        Parameters
        ----------
        path: str
            Path to SNANA-format text file containing data to be fit
        filt_map: dict, optional
            Dictionary providing mapping between filter names in file and BayeSN filters. Defaults to empty dictionary
        peak_mjd_key: str, optional
            Key to be used for peak MJD in SNANA text file meta. Defaults to 'SEARCH_PEAKMJD'
        print_summary: Boolean, optional
            Specifies whether to print fit summary
        file_prefix: str, optional
            Prefix of name for output files containing summary table and MCMC samples. Default to None, in which case
            output files will not be saved and only returned for use in script.
        drop_bands: array-like, optional
            List of bands to be ignored during fitting. Defaults to empty list
        fix_tmax: Boolean, optional
            If True, tmax will not be inferred and fiducial value in file meta will be fixed. Defaults to False.
        fix_theta: float, optional
            Value to fix theta at during fitting. Defaults to False, meaning that theta will be inferred during fitting
            rather than fixed.
        fix_AV: float, optional
            Value to fix AV at during fitting. Defaults to False, meaning that AV will be inferred during fitting
            rather than fixed.
        RV: float, optional
            Value to fix RV at during fitting. Defaults to False, meaning that default model RV treatment will be used.
        mu_R: float, optional
            Value of mean of RV distribution to be used during fitting. Defaults to False, meaning that default model
            RV treatment will be used. If specified, sigma_R must also be specified.
        sigma_R: float, optional
            Value of standard deviation of RV distribution. Defaults to False, meaning that default model RV treatment
            will be used.
        mag: Boolean, optional
            Specifies whether data is mag or flux. If True, data is assumed to be mag and is automatically converted to
            flux before fitting.

        Returns
        -------

        samples: dict
            Dictionary containing parameter names as keys and MCMC samples as values
        sn_props: tuple
            Tuple containing SN redshift and MW E(B-V), which can be useful to have in memory when making plots

        """
        meta, lcdata = sncosmo.read_snana_ascii(path, default_tablename='OBS')
        lcdata = lcdata['OBS'].to_pandas()

        t = lcdata.MJD.values
        flux = lcdata.FLUXCAL.values
        flux_err = lcdata.FLUXCALERR.values
        filters = lcdata.FLT.values
        peak_mjd = meta[peak_mjd_key]
        z = meta['REDSHIFT_HELIO']
        ebv_mw = meta['MWEBV']
        zpt = meta.get('ZP_FLUXCAL', self.ZPT)  # header ZP overrides the configured default
        if zpt != self.ZPT:
            print(f'Using ZP_FLUXCAL={zpt} from data header')
        self.ZPT = zpt

        samples, sn_props = self.fit(t, flux, flux_err, filters, z, ebv_mw=ebv_mw, peak_mjd=peak_mjd, filt_map=filt_map,
                                     print_summary=print_summary, file_prefix=file_prefix, drop_bands=drop_bands,
                                     fix_tmax=fix_tmax, fix_theta=fix_theta, fix_AV=fix_AV, RV=RV, mu_R=mu_R,
                                     sigma_R=sigma_R, mag=mag)

        return samples, sn_props

    def fit(self, t, flux, flux_err, filters, z, ebv_mw=0, peak_mjd=None, filt_map={}, print_summary=True,
            file_prefix=None, drop_bands=[], fix_tmax=False, fix_theta=False, fix_AV=False, RV=False, mu_R=False,
            sigma_R=False, mag=False, zpt=None):
        """
        Method to fit light curve data loaded into memory with BayeSN model

        Parameters
        ----------
        t: array-like
            Set of MJDs/rest-frame phases for light curve data to be fit. If you pass MJD and also a peak_mjd, values
            will automatically be converted to rest-frame phases
        flux: array-like
            Set of fluxes/mags for light curve data to be fit. Despite the name, you can use mags and if mag=True data
            will be automatically converted into flux for fitting.
        flux_err: array-like
            Set of flux/mag errors for light curve data to be fit. Despite the name, you can use mags and if mag=True
            data will be automatically converted into flux for fitting.
        filters: array-like
            Set of filters that flux/flux_err are measurements for, telling BayeSN which filters to use when fitting
            data. Must be of same length as flux/flux_err i.e. specify the filter for each data point individually
        z: float
            Heliocentric redshift of SN to be used when fitting
        ebv_mw: float, optional
            Milky Way E(B-V) value of SN. Defaults to 0.
        peak_mjd: float or Boolean, optional
            Fiducial value for maximum MJD of SN, used to convert phases to rest-frame. Note that this value only needs
            to be rough as BayeSN will fit for the time of maximum. However, if you set fix_tmax=True then this will
            be fixed as the time of maximum. Defaults to False, meaning that the code will assume phases are already
            rest-frame rather than MJD and will not do any conversion
        filt_map: dict, optional
            Dictionary providing mapping between filter names in file and BayeSN filters. Defaults to empty dictionary
        print_summary: Boolean, optional
            Specifies whether to print fit summary
        file_prefix: str, optional
            Prefix of name for output files containing summary table and MCMC samples. Default to None, in which case
            output files will not be saved and only returned for use in script.
        drop_bands: array-like, optional
            List of bands to be ignored during fitting. Defaults to empty list
        fix_tmax: Boolean, optional
            If True, tmax will not be inferred and fiducial value in file meta will be fixed. Defaults to False.
        fix_theta: float, optional
            Value to fix theta at during fitting. Defaults to False, meaning that theta will be inferred during fitting
            rather than fixed.
        fix_AV: float, optional
            Value to fix AV at during fitting. Defaults to False, meaning that AV will be inferred during fitting
            rather than fixed.
        RV: float, optional
            Value to fix RV at during fitting. Defaults to False, meaning that default model RV treatment will be used.
        mu_R: float, optional
            Value of mean of RV distribution to be used during fitting. Defaults to False, meaning that default model
            RV treatment will be used. If specified, sigma_R must also be specified.
        sigma_R: float, optional
            Value of standard deviation of RV distribution. Defaults to False, meaning that default model RV treatment
            will be used.
        mag: Boolean, optional
            Specifies whether data is mag or flux. If True, data is assumed to be mag and is automatically converted to
            flux before fitting.

        Returns
        -------

        samples: dict
            Dictionary containing parameter names as keys and MCMC samples as values
        sn_props: tuple
            Tuple containing SN redshift and MW E(B-V), which can be useful to have in memory when making plots

        """
        if type(drop_bands) == str:
            drop_bands = [drop_bands]
        if zpt is not None:
            self.ZPT = zpt  # caller-supplied FLUXCAL zeropoint for raw arrays
        t, flux, flux_err, filters = np.array(t), np.array(flux), np.array(flux_err), np.array(filters)
        if mag:  # Convert data from mag into FLUXCAL
            flux = np.power(10, (self.ZPT - flux) / 2.5)
            flux_err = (np.log(10) / 2.5) * flux * flux_err
        if peak_mjd is not None:
            t = (t - peak_mjd) / (1 + z)
        flux = flux[(t > self.tau_knots.min()) & (t < self.tau_knots.max())]
        flux_err = flux_err[(t > self.tau_knots.min()) & (t < self.tau_knots.max())]
        filters = filters[(t > self.tau_knots.min()) & (t < self.tau_knots.max())]
        filters = np.array([filt_map.get(filter, filter) for filter in filters])
        t = t[(t > self.tau_knots.min()) & (t < self.tau_knots.max())]

        # Prepare filters
        for f in np.unique(filters):
            if f not in self.band_dict.keys():
                raise ValueError(f'Filter "{filter}" not defined in BayeSN, either add a mapping to filt_map to ensure '
                                 f'that your filter names match up with ones built-in or add some custom filters if '
                                 f'you want to use your own')
            if z > (self.band_lim_dict[f][0] / self.l_knots[0] - 1) or z < (
                    self.band_lim_dict[f][1] / self.l_knots[-1] - 1):
                drop_bands.append(f)
        for f in drop_bands:
            inds = filters != f
            flux = flux[inds]
            flux_err = flux_err[inds]
            filters = filters[inds]
            t = t[inds]
        band_indices = np.array([self.band_dict[filt_map.get(filter, filter)] for filter in filters])

        n_data = len(t)
        if n_data == 0:
            raise ValueError('No data in rest-frame phase range covered by model, maybe you gave the wrong peak MJD?')
        # Set up and populate data array
        data = jnp.zeros((10, n_data, 1))
        data = data.at[0, :, 0].set(t)
        data = data.at[1, :, 0].set(flux)
        data = data.at[2, :, 0].set(flux_err)
        data = data.at[4, :, 0].set(band_indices)
        data = data.at[5, :, 0].set(np.full_like(t, z))
        data = data.at[7, :, 0].set(np.full_like(t, self.cosmo.distmod(z).value))
        data = data.at[8, :, 0].set(np.full_like(t, ebv_mw))
        data = data.at[9, :, 0].set(np.ones_like(t))

        # data is a jax array, so the weights must be too or the traced band indices cannot index them
        band_weights = jnp.asarray(self._calculate_band_weights(data[-5, 0, :], data[-2, 0, :]))

        # Update dust parameters if specified manually
        if RV == 'uniform':
            nuts_kernel = NUTS(self.fit_model_uniformRV, adapt_step_size=True, init_strategy=init_to_median(),
                               max_tree_depth=10)
        else:
            if RV:
                self.RV = jnp.array(RV)
                self.model_type = 'fixed_RV'
            elif mu_R:
                if not sigma_R:
                    raise ValueError('You have set a custom mu_R, please also set a custom sigma_R')
                self.mu_R = jnp.array(mu_R)
                self.sigma_R = jnp.array(sigma_R)
                self.model_type = 'pop_RV'
            if self.model_type == 'fixed_RV':
                nuts_kernel = NUTS(self.fit_model_globalRV, adapt_step_size=True, init_strategy=init_to_median(),
                                   max_tree_depth=10)
            elif self.model_type == 'pop_RV':
                nuts_kernel = NUTS(self.fit_model_popRV, adapt_step_size=True, init_strategy=init_to_median(),
                                   max_tree_depth=10)
        mcmc = MCMC(nuts_kernel, num_samples=250, num_warmup=250, num_chains=4, chain_method='parallel')
        rng = PRNGKey(0)

        theta_val = 0
        if fix_theta:
            theta_val = fix_theta
            fix_theta = True
        AV_val = 0
        if fix_AV:
            AV_val = fix_AV
            fix_AV = True

        mcmc.run(rng, data, band_weights, fix_tmax, fix_theta, theta_val, fix_AV, AV_val,
                 extra_fields=('potential_energy',))
        if print_summary:
            mcmc.print_summary()
        samples = mcmc.get_samples(group_by_chain=True)
        if peak_mjd is not None:
            samples['peak_MJD'] = peak_mjd + samples['tmax'] * (1 + z)
        muhat = self.cosmo.distmod(z).value
        muhat_err = 5
        Ds_err = jnp.sqrt(muhat_err * muhat_err + self.sigma0 * self.sigma0)
        samples['mu'] = np.random.default_rng(0).normal(  # fixed seed so repeat fits agree
            (samples['Ds'] * np.power(muhat_err, 2) + muhat * np.power(self.sigma0, 2)) / np.power(Ds_err, 2),
            np.sqrt((np.power(self.sigma0, 2) * np.power(muhat_err, 2)) / np.power(Ds_err, 2)))
        samples['delM'] = samples['Ds'] - samples['mu']
        if fix_tmax:
            samples['tmax'] = jnp.zeros_like(samples['tmax'])
        if fix_theta:
            samples['theta'] = jnp.full_like(samples['theta'], theta_val)
        if fix_AV:
            samples['AV'] = jnp.full_like(samples['AV'], AV_val)

        if file_prefix is not None:
            summary = arviz.summary(samples)
            summary.to_csv(f'{file_prefix}_fit_summary.csv')
            with open(f'{file_prefix}_chains.pkl', 'wb') as file:
                pickle.dump(samples, file)

        sn_props = (z, ebv_mw)

        return samples, sn_props

    def postprocess(self, samples, args):
        """
        Function to postprocess BayeSN output. Applies transformations to some parameters e.g. ensuring consistency for
        W1 and theta, as flipping the sign in front of W1 and theta will lead to an identical result. Saves output
        chains and calculated a fit summary

        Parameters
        ----------
        samples: dict
            Output of MCMC, dictionary containing posterior samples for each parameter with parameter names as keys
        args: dict
            dictionary of arguments to define model based on input yaml file and command line arguments

        Returns
        -------

        """
        start = time.time()
        if 'W1' in samples.keys():  # If training
            with open(os.path.join(args['outputdir'], 'initial_chains.pkl'), 'wb') as file:
                pickle.dump(samples, file)
            # Sign flipping-----------------
            J_R = spline_coeffs_irr([6200.0], self.l_knots, invKD_irr(self.l_knots))
            J_10 = spline_coeffs_irr([10.0], self.tau_knots, invKD_irr(self.tau_knots))
            J_0 = spline_coeffs_irr([0.0], self.tau_knots, invKD_irr(self.tau_knots))
            W1 = np.reshape(samples['W1'], (
                samples['W1'].shape[0], samples['W1'].shape[1], self.l_knots.shape[0], self.tau_knots.shape[0]),
                            order='F')
            N_chains = W1.shape[0]
            sign = np.zeros(N_chains)
            for chain in range(N_chains):
                chain_W1 = np.mean(W1[chain, ...], axis=0)
                chain_sign = np.sign(
                    np.squeeze(np.matmul(J_R, np.matmul(chain_W1, J_10.T))) - np.squeeze(
                        np.matmul(J_R, np.matmul(chain_W1, J_0.T))))
                sign[chain] = chain_sign
            samples["W1"] = samples["W1"] * sign[:, None, None]
            samples["theta"] = samples["theta"] * sign[:, None, None]
            # Modify W1 and theta----------------
            theta_std = np.std(samples["theta"], axis=2)
            samples['theta'] = samples['theta'] / theta_std[..., None]
            samples['W1'] = samples['W1'] * theta_std[..., None]

            # Save best fit global params to files for easy inspection and reading in------
            W0 = np.mean(samples['W0'], axis=[0, 1]).reshape((self.l_knots.shape[0], self.tau_knots.shape[0]),
                                                             order='F')
            W1 = np.mean(samples['W1'], axis=[0, 1]).reshape((self.l_knots.shape[0], self.tau_knots.shape[0]),
                                                             order='F')

            L_Sigma = np.matmul(np.diag(np.mean(samples['sigmaepsilon'], axis=[0, 1])),
                                np.mean(samples['L_Omega'], axis=[0, 1]))
            sigma0 = np.mean(samples['sigma0'])

            tauA = np.mean(samples['tauA'])

            yaml_data = {
                'M0': float(self.M0),
                'SIGMA0': float(sigma0),
                'TAUA': float(tauA),
                'TAU_KNOTS': self.tau_knots.tolist(),
                'L_KNOTS': self.l_knots.tolist(),
                'W0': W0.tolist(),
                'W1': W1.tolist(),
                'L_SIGMA_EPSILON': L_Sigma.tolist()
            }

            if 'singlerv' in args['mode'].lower():
                yaml_data['RV'] = float(np.mean(samples['RV']))
            elif 'poprv' in args['mode'].lower():
                yaml_data['MUR'] = float(np.mean(samples['mu_R']))
                yaml_data['SIGMAR'] = float(np.mean(samples['sigma_R']))

            with open(os.path.join(args['outputdir'], 'bayesn.yaml'), 'w') as file:
                yaml.dump(yaml_data, file)

        z_HEL = self.data[-5, 0, :]
        muhat = self.data[-3, 0, :]

        if args['mode'] == 'fitting':
            muhat_err = 5
            Ds_err = jnp.sqrt(muhat_err * muhat_err + self.sigma0 * self.sigma0)
            # fixed seed so the sigma0 draw is identical across fits and cancels in any systematic difference
            samples['mu'] = np.random.default_rng(0).normal(
                (samples['Ds'] * np.power(muhat_err, 2) + muhat * np.power(self.sigma0, 2)) /
                np.power(Ds_err, 2),
                np.sqrt((np.power(self.sigma0, 2) * np.power(muhat_err, 2)) / np.power(Ds_err, 2)))
            samples['delM'] = samples['Ds'] - samples['mu']
            if 'tmax' in samples.keys():  # Convert tmax samples into peak_MJD samples
                samples['peak_MJD'] = self.peak_mjds[None, None, :] + samples['tmax'] * (
                            1 + z_HEL[None, None, :])

            # Compute FITPROB (must be before LCPLOT generation which corrupts self.band_weights)
            fitprob, fitchi2, ndof = self.compute_fitprob(samples, batch_size=args.get('batch_size'))

            textfile_prefix = args.get('textfile_prefix')

            # Create lcplot file
            t = np.arange(self.tau_knots[0], self.tau_knots[-1], 2)

            if args['num_lcplot'] is None:
                num_lcplot = self.data.shape[-1]
            else:
                num_lcplot = args['num_lcplot']

            if textfile_prefix and num_lcplot > 0:
                bands_by_cid = self.lcplot_data.groupby('CID')['FLT'].unique().to_dict()
                bands = [list(bands_by_cid.get(sn, [])) for sn in self.sn_list]
                f = self.get_flux_from_chains(t, bands, samples, self.data[-5, 0, :], self.data[-2, 0, :],
                                              num_samples=None, num_sne=num_lcplot,
                                              mag=False, mean=not args['save_fit_errors'])
                f, ferr = f.mean(axis=1), f.std(axis=1)

                self.lcplot_data['DATA_FLAG'] = 1
                z_hel = self.data[-5, 0, :]
                fit_dfs = []
                for i, sn in enumerate(self.lcplot_data.CID.unique()):
                    fit_df = pd.DataFrame()
                    fit_df['MJD'] = (self.peak_mjds[i] + t * (1 + z_hel[i])).repeat(len(bands[i]))
                    fit_df['FLUXCAL'] = f[i, :len(bands[i]), :].flatten(order='F')
                    fit_df['FLUXCALERR'] = ferr[i, :len(bands[i]), :].flatten(order='F')
                    fit_df['FLT'] = np.tile(bands[i], len(t))
                    fit_df['CID'] = sn
                    fit_df['DATA_FLAG'] = 0
                    fit_dfs.append(fit_df)
                self.lcplot_data = pd.concat([self.lcplot_data] + fit_dfs, ignore_index=True)

                self.lcplot_data = self.lcplot_data.sort_values(by=['CID', 'DATA_FLAG', 'MJD'])
                lcplot_table = self.lcplot_data.copy()
                lcplot_table.insert(0, 'VARNAMES:', 'SN:')
                sncosmo.write_lc(lcplot_table,
                                os.path.join(args['outputdir'], f'{textfile_prefix}.LCPLOT.TEXT'),
                                format='ascii', metachar='')

            # Create FITRES file
            # Record the tag and commit from each code checkout.
            SNANA_DIR = os.environ.get('SNANA_DIR', 'NULL')
            if SNANA_DIR != 'NULL':
                ret = subprocess.run(['git', 'describe', '--always', '--tags', '--long'],
                                     cwd=SNANA_DIR, capture_output=True, text=True)
                snana_version = ret.stdout.strip()
            else:
                snana_version = 'NULL'
            ret = subprocess.run(['git', 'describe', '--always', '--tags', '--long'],
                                 cwd=os.path.dirname(__file__), capture_output=True, text=True, check=True)
            bayesn_version = ret.stdout.strip()
            self.fitres_table.meta = {'#\n# SNANA_VERSION:': snana_version,
                                      '# BAYESN_VERSION:': bayesn_version,
                                      '# VERSION_PHOTOMETRY:': args.get('version_photometry', args.get('data_table')),
                                      '# TABLE NAME:': 'FITRES\n#'}

            n_sn = samples['mu'].shape[-1]
            drop_keys = ['diverging', '_auto_latent']
            for key in drop_keys:
                if key in samples.keys():
                    del samples[key]
            if args['save_summary']:
                summary = arviz.summary(samples)
                if textfile_prefix:
                    summary.to_csv(os.path.join(args['outputdir'], f'{textfile_prefix}.SUMMARY.TEXT'))
                summary_subset = summary[~summary.index.str.contains('tform')]
                rhat = summary_subset.r_hat.values
                sn_rhat = np.array([rhat[i::n_sn] for i in range(n_sn)])
                self.fitres_table['MEANRHAT'] = sn_rhat.mean(axis=1)
                self.fitres_table['MAXRHAT'] = sn_rhat.max(axis=1)
            self.fitres_table['MU_LCFIT'] = samples['mu'].mean(axis=(0, 1))
            self.fitres_table['MUERR_LCFIT'] = samples['mu'].std(axis=(0, 1))
            self.fitres_table['THETA'] = samples['theta'].mean(axis=(0, 1))
            self.fitres_table['THETAERR'] = samples['theta'].std(axis=(0, 1))
            self.fitres_table['AV'] = samples['AV'].mean(axis=(0, 1))
            self.fitres_table['AVERR'] = samples['AV'].std(axis=(0, 1))
            self.fitres_table['PEAKMJD'] = samples['peak_MJD'].mean(axis=(0, 1))
            self.fitres_table['PEAKMJDERR'] = samples['peak_MJD'].std(axis=(0, 1))
            self.fitres_table['FITCHI2'] = np.array(fitchi2)
            self.fitres_table['NDOF'] = ndof
            self.fitres_table['FITPROB'] = fitprob
            # if not args['fit_method'] == 'vi':
            self.fitres_table.round(4)

            drop_count = pd.isna(self.fitres_table['MU_LCFIT']).sum()
            self.fitres_table = self.fitres_table[~pd.isna(self.fitres_table['MU_LCFIT'])]

            # Reorder to put SIM columns last
            new_cols = [col for col in self.fitres_table.columns if 'SIM' not in col] + \
                       [col for col in self.fitres_table.columns if 'SIM' in col]
            self.fitres_table = self.fitres_table[new_cols]

            if textfile_prefix:
                sncosmo.write_lc(self.fitres_table,
                                os.path.join(args['outputdir'], f'{textfile_prefix}.FITRES.TEXT'),
                                fmt="snana", metachar="")
                if hasattr(self, 'all_table'):
                    sncosmo.write_lc(self.all_table,
                                    os.path.join(args['outputdir'], f'{textfile_prefix}.LCSUMMARY.TEXT'),
                                    fmt="snana", metachar="")


            if args.get('npzfile_prefix'):
                filename = os.path.join(args['outputdir'], f'{args["npzfile_prefix"]}.FITRES.NPZ')
                columns = {name: np.asarray(self.fitres_table[name]) for name in self.fitres_table.colnames
                           if name != 'VARNAMES:'}
                with open(filename, 'wb') as file:
                    np.savez_compressed(file, **columns)
                header = {
                    'SNANA_VERSION': snana_version,
                    'BAYESN_VERSION': bayesn_version,
                    'VERSION_PHOTOMETRY': args.get('version_photometry', args.get('data_table')),
                    'PROGRAM_NAME': 'run_bayesn',
                    'TABLE_NAME': 'FITRES',
                    'FITMODEL_NAME': self.model_dir,
                }
                with zipfile.ZipFile(filename, 'a') as file:
                    file.comment = json.dumps(header).encode('utf-8')

        yaml_prefix = args.get('textfile_prefix') or args.get('npzfile_prefix')
        if args['snana'] and yaml_prefix:
            self.end_time = time.time()
            cpu_time = self.end_time - self.start_time
            # Output yaml
            out_dict = {
                'SNANA_VERSION': snana_version,
                'BAYESN_VERSION': bayesn_version,
                'ABORT_IF_ZERO': 1,
                'SURVEY': self.survey,
                'IDSURVEY': int(self.survey_id),
                'NEVT_TOT': self.data.shape[-1],
                'NEVT_LC_CUTS': self.data.shape[-1],
                'NEVT_LCFIT_CUTS': int(self.data.shape[-1] - drop_count),
                'CPU_MINUTES': round(cpu_time / 60, 2),
                'SYSTEMATICS': self._syst is not None,
            }
            if 'training_draw_index' in args:
                out_dict['TRAINING_REALISATION'] = args['training_realisation']
                out_dict['TRAINING_DRAW_INDEX'] = args['training_draw_index']
            with open(f'{yaml_prefix}.YAML', 'w') as file:
                yaml.dump(out_dict, file)

        if not (args['mode'] == 'fitting' and args['snana']):
            # Save convergence data for each parameter to csv file
            summary = arviz.summary(samples)
            summary.to_csv(os.path.join(args['outputdir'], 'fit_summary.csv'))

            with open(os.path.join(args['outputdir'], 'chains.pkl'), 'wb') as file:
                pickle.dump(samples, file)

            with open(os.path.join(args['outputdir'], 'input.yaml'), 'w') as file:
                yaml.dump({k: v for k, v in args.items() if k != 'sncid_list'}, file)  # derived, and not yaml-safe
        end = time.time()
        print(f'Postprocess time: {end - start:.2f} seconds')
        return

    def process_dataset(self, args):
        """
        Processes a data set to be used by the numpyro model.

        This will read in SNANA-format files, either in text or FITS format. This will read through all light curves and
        work out the maximum number of data points for a single object - all others will then be padded to match this
        size. This is required because to benefit from the GPU, we need to have a fixed array structure allowing us to
        calculate flux integrals from parameter values across the whole sample in a single tensor operation. A mask is
        applied in the model to ensure that these padded values do not contribute to the likelihood.

        Generated data set is saved to the SEDmodel.data attribute, while the J_t matrices used to interpolate the W0,
        W1 and epsilon matrices are also calculated and saved to the SEDmodel.J_t attribute. Observer-frame band
        weights, including the effect of Milky Way extinction, are also calculated for the data set and saved to the
        SEDmodel.band_weights attribute.

        Parameters
        ----------
        args: dict
            Combination of arguments from input yaml file and command line overrides, defines model wavelength range
            and data set to load

        """
        if 'version_photometry' not in args.keys() and 'data_table' not in args.keys():
            raise ValueError('Please pass either data_dir (for a directory containing all SNANA files such as a '
                             'simulation output) or a combination of data_table and data_root')
        if 'data_table' in args.keys() and 'data_root' not in args.keys():
            raise ValueError('If using data_table, please also pass data_root (which defines the location that the '
                             'paths in data_table are defined with respect to)')
        survey_dict = {}
        c = 299792.458
        tau_min = float(np.asarray(self.tau_knots).min())
        tau_max = float(np.asarray(self.tau_knots).max())
        l_min = float(np.asarray(self.l_knots)[0])
        l_max = float(np.asarray(self.l_knots)[-1])

        mwebv_scale = args.get("mwebv_scale", 1)
        mwebv_shift = args.get("mwebv_shift", 0)
        z_final_shift = args.get("redshift_final_shift") or 0.0

        if 'version_photometry' in args.keys():  # If using all files in directory
            data_dir = args['version_photometry']
            if args['snana']:  # Assuming you're using SNANA running on Perlmutter or a similar cluster
                # Look in standard public repositories for real data/simulations
                dir_list = ['SNDATA_ROOT/lcmerge', 'SNDATA_ROOT/SIM']
                sim_list = np.loadtxt(os.path.join(os.environ.get('SNDATA_ROOT'), 'SIM', 'PATH_SNDATA_SIM.LIST'), dtype=str)
                dir_list = dir_list + list([sim_dir[1:] for sim_dir in sim_list])
                pdp = [path[1:] if path[0] == '$' else path for path in args['private_data_path']]
                dir_list = dir_list + pdp  # Add any private data directories
                found_in = []
                for dir in dir_list:
                    if os.path.isabs(dir):
                        path = os.path.join(dir, data_dir)
                    else:  # leading element is an environment variable, e.g. SNDATA_ROOT/SIM
                        root_split = dir.split('/')
                        path = os.path.join(os.environ.get(root_split[0], 'NULL'), *root_split[1:], data_dir)
                    if os.path.exists(path):
                        found_in.append(path)
                if len(found_in) == 0:
                    raise ValueError(f'Requested photometry {data_dir} was not found in any of the usual public '
                                     f'locations, maybe you need to specify an additional private data location')
                elif len(found_in) > 1:
                    raise ValueError(f'Requested photometry {data_dir} was found in multiple locations, please remove '
                                     f'duplicates and ensure the one you want to use remains')
                data_dir = found_in[0]
                # Load up SNANA survey definitions file
                survey_def_path = os.path.join(os.environ.get('SNDATA_ROOT'), 'SURVEY.DEF')
                with open(survey_def_path) as fp:
                    for line in fp:
                        if line[:line.find(':')] == 'SURVEY':
                            split = line.split()
                            survey_dict[split[1]] = split[2]
            sample_name = os.path.split(data_dir)[-1]
            list_file = os.path.join(data_dir, f'{os.path.split(data_dir)[-1]}.LIST')
            sn_list = np.atleast_1d(np.loadtxt(list_file, dtype='str'))
            file_format = sn_list[0].split('.')[1]
            map_dict = args['map']
            n_obs = []
            all_lcs = []
            t_ranges = []
            sne, peak_mjds = [], []
            # For FITRES table
            idsurvey, sn_type, field, cutflag_snana, z_hels, z_hel_errs, z_hds, z_hd_errs = [], [], [], [], [], [], [], []
            snrmax1s, snrmax2s, snrmax3s = [], [], []
            vpecs, vpec_errs, mwebvs, host_logmasses, host_logmass_errs = [], [], [], [], []
            nepoch = []
            sim_gentypes, sim_template_ids, sim_libids, sim_zcmbs, sim_vpecs, sim_dlmags, sim_pkmjds, sim_thetas, \
            sim_AVs, sim_RVs = [], [], [], [], [], [], [], [], [], []
            # --------
            used_bands, used_band_dict = ['NULL_BAND'], {0: 0}
            print('Reading light curves...')
            if file_format.lower() == 'fits':  # If FITS format
                for sn_file_ind, sn_file in tqdm(enumerate(sn_list), total=len(sn_list)):
                    head_file = os.path.join(data_dir, f'{sn_file}')
                    if not os.path.exists(head_file):
                        head_file = os.path.join(data_dir, f'{sn_file}.gz')  # Look for .fits.gz if .fits not found
                    with fits.open(head_file) as hdu:
                        self.survey = hdu[0].header.get('SURVEY', 'NULL')
                        zpt = hdu[0].header.get('ZP_FLUXCAL', self.ZPT)  # header ZP overrides the configured default
                        head_data = np.array(hdu[1].data).view(np.ndarray)
                    if sn_file_ind > 0 and zpt != self.ZPT:
                        raise ValueError(f'ZP_FLUXCAL differs across files ({self.ZPT} vs {zpt}); one zeropoint per run')
                    if zpt != self.ZPT:
                        print(f'Using ZP_FLUXCAL={zpt} from data header')
                    self.ZPT = zpt
                    self.survey_id = survey_dict.get(self.survey, 0)
                    phot_file = head_file.replace("HEAD", "PHOT")
                    head_data = head_data.byteswap().newbyteorder()
                    phot_data = fits.getdata(phot_file, 1, view=np.ndarray, memmap=True)
                    if sn_file_ind == 0:
                        # Check if sim or real data
                        self.sim = 'SIM_REDSHIFT_HELIO' in head_data.dtype.names
                        if not self.sim:
                            args['njobtot'] = args['jobsplit'][1]
                    n_sne_in_file = head_data.shape[0]
                    use_in_run = (np.arange(1, n_sne_in_file + 1) - args['jobid']) % args['njobtot'] == 0
                    idx = np.where(use_in_run)[0]
                    head_names = head_data.dtype.names

                    # All per-SN arrays from head_data, with defaults for optional fields.
                    snid_decoded = (np.char.decode(head_data['SNID'], 'utf-8')
                                    if head_data['SNID'].dtype.kind == 'S'
                                    else head_data['SNID'].astype(str))
                    snid_decoded = np.char.strip(snid_decoded)
                    peakmjd_arr = head_data[args['peakmjd_key']]
                    zhel_arr = head_data['REDSHIFT_HELIO'] + z_final_shift
                    zcmb_arr = head_data['REDSHIFT_FINAL'] + z_final_shift
                    zhel_err_arr = head_data['REDSHIFT_HELIO_ERR'] if 'REDSHIFT_HELIO_ERR' in head_names else np.full(n_sne_in_file, 5e-4)
                    zcmb_err_arr = head_data['REDSHIFT_FINAL_ERR'] if 'REDSHIFT_FINAL_ERR' in head_names else np.full(n_sne_in_file, 5e-4)
                    vpec_arr = head_data['VPEC'] if 'VPEC' in head_names else np.full(n_sne_in_file, 0.0)
                    vpec_err_arr = head_data['VPEC_ERR'] if 'VPEC_ERR' in head_names else np.full(n_sne_in_file, self.sigma_pec * 3e5)
                    mwebv_arr = head_data['MWEBV'] if 'MWEBV' in head_names else np.full(n_sne_in_file, 0.0)
                    mass_arr = head_data['HOSTGAL_LOGMASS'] if 'HOSTGAL_LOGMASS' in head_names else np.full(n_sne_in_file, -9.0)
                    mass_err_arr = head_data['HOSTGAL_LOGMASS_ERR'] if 'HOSTGAL_LOGMASS_ERR' in head_names else np.full(n_sne_in_file, -9.0)
                    type_arr = head_data['TYPE'] if 'TYPE' in head_names else np.full(n_sne_in_file, 0)
                    field_arr = head_data['FIELD'] if 'FIELD' in head_names else np.full(n_sne_in_file, 'VOID')
                    zpec_arr = np.sqrt((1 + vpec_arr / c) / (1 - vpec_arr / c)) - 1
                    zhd_arr = (1 + zcmb_arr) / (1 + zpec_arr) - 1

                    # Per-SN job/CID-list mask: SNe this job will actually process.
                    job_per_sn = np.zeros(n_sne_in_file, dtype=bool)
                    job_per_sn[idx] = True
                    if args['sncid_list'] is not None:
                        job_per_sn &= np.array([s in args['sncid_list'] for s in snid_decoded])

                    # Per-row keep mask, built from PTROBS bounds of kept SNe only.
                    # Boolean-indexing the memmap'd phot_data lets the OS page in
                    # only those rows for partitioned jobs.
                    ptr_min = head_data['PTROBS_MIN'] - 1
                    ptr_max = head_data['PTROBS_MAX']
                    row_keep = np.zeros(len(phot_data), dtype=bool)
                    for k in np.where(job_per_sn)[0]:
                        row_keep[ptr_min[k]:ptr_max[k]] = True
                    sn_idx = np.full(len(phot_data), -1, dtype=np.int64)
                    for k in np.where(job_per_sn)[0]:
                        sn_idx[ptr_min[k]:ptr_max[k]] = k
                    sn_idx = sn_idx[row_keep]

                    phot_data = phot_data[row_keep][['MJD', 'BAND', 'FLUXCAL', 'FLUXCALERR']]
                    phot_data = phot_data.byteswap().newbyteorder()
                    phot_df = pd.DataFrame(phot_data, columns=phot_data.dtype.names)
                    phot_df['BAND'] = phot_df['BAND'].str.decode('utf-8').str.strip()

                    for f in phot_df['BAND'].unique():
                        if f not in map_dict:
                            map_dict[f] = f
                    phot_df['FLT'] = phot_df['BAND'].map(map_dict)

                    zhel_per_obs = zhel_arr[sn_idx]
                    phot_df['t'] = (phot_df['MJD'].values - peakmjd_arr[sn_idx]) / (1 + zhel_per_obs)
                    phot_df['flux'] = phot_df['FLUXCAL'].values
                    phot_df['flux_err'] = np.maximum(
                        phot_df['FLUXCALERR'].values,
                        args['error_floor'] * (np.log(10) / 2.5) * phot_df['flux'].values)

                    # Per-row keep: redshift coverage, dropna, t-range.
                    keep = np.ones(len(phot_df), dtype=bool)
                    flt_arr = phot_df['FLT'].values
                    band_z_lims = {f: (self.band_lim_dict[f][0] / l_min - 1,
                                       self.band_lim_dict[f][1] / l_max - 1)
                                   for f in phot_df['FLT'].unique()}
                    for f, (zlo, zhi) in band_z_lims.items():
                        bad = (flt_arr == f) & ((zhel_per_obs > zlo) | (zhel_per_obs < zhi))
                        keep &= ~bad
                    keep &= ~np.isnan(phot_df['flux'].values) & ~np.isnan(phot_df['flux_err'].values)
                    keep &= (phot_df['t'].values > tau_min) & (phot_df['t'].values < tau_max)
                    phot_df = phot_df.iloc[keep].reset_index(drop=True)
                    sn_idx = sn_idx[keep]

                    for f in phot_df['FLT'].unique():
                        if f not in used_bands:
                            used_bands.append(f)
                            try:
                                used_band_dict[self.band_dict[f]] = len(used_bands) - 1
                            except KeyError:
                                raise KeyError(
                                    f'Filter {f} not present in BayeSN, check your filter mapping')
                    phot_df['band_indices'] = phot_df['FLT'].map(self.band_dict).map(used_band_dict)
                    phot_df['zp'] = phot_df['FLT'].map(self.zp_dict)

                    phot_df['MAG'] = self.ZPT - 2.5 * np.log10(phot_df['flux'].values)
                    phot_df['MAGERR'] = (2.5 / np.log(10)) * phot_df['flux_err'].values / phot_df['flux'].values
                    phot_df['redshift'] = zhel_arr[sn_idx]
                    phot_df['redshift_error'] = zhel_err_arr[sn_idx]
                    phot_df['MWEBV'] = mwebv_arr[sn_idx]
                    phot_df['MWEBV'] *= mwebv_scale
                    mwebv_arr[sn_idx] *= mwebv_scale #consistency with ASCII tables
                    phot_df['MWEBV'] += mwebv_shift
                    mwebv_arr[sn_idx] += mwebv_shift
                    phot_df['mass'] = mass_arr[sn_idx]
                    phot_df['dist_mod'] = 0.0
                    phot_df['mask'] = 1

                    sn_starts = np.searchsorted(sn_idx, np.arange(n_sne_in_file), side='left')
                    sn_ends = np.searchsorted(sn_idx, np.arange(n_sne_in_file), side='right')

                    phot_df = phot_df[
                        ['t', 'flux', 'flux_err', 'MAG', 'MAGERR', 'mass', 'band_indices', 'redshift',
                         'redshift_error', 'dist_mod', 'MWEBV', 'mask', 'MJD', 'FLT']]

                    keep_mask = sn_ends > sn_starts
                    n_kept = int(keep_mask.sum())
                    sn_lengths = (sn_ends[keep_mask] - sn_starts[keep_mask]).tolist()

                    sne.extend(snid_decoded[keep_mask].tolist())
                    peak_mjds.extend(peakmjd_arr[keep_mask])
                    sn_type.extend(type_arr[keep_mask])
                    field.extend(field_arr[keep_mask])
                    z_hels.extend(zhel_arr[keep_mask])
                    z_hel_errs.extend(zhel_err_arr[keep_mask])
                    z_hds.extend(zhd_arr[keep_mask])
                    z_hd_errs.extend(zcmb_err_arr[keep_mask])
                    vpecs.extend(vpec_arr[keep_mask])
                    vpec_errs.extend(vpec_err_arr[keep_mask])
                    mwebvs.extend(mwebv_arr[keep_mask])
                    host_logmasses.extend(mass_arr[keep_mask])
                    host_logmass_errs.extend(mass_err_arr[keep_mask])
                    n_obs.extend(sn_lengths)
                    nepoch.extend(sn_lengths)
                    if self.sim:
                        sim_gentypes.extend(head_data['SIM_GENTYPE'][keep_mask])
                        sim_template_ids.extend(head_data['SIM_TEMPLATE_INDEX'][keep_mask])
                        sim_libids.extend(head_data['SIM_LIBID'][keep_mask])
                        sim_zcmbs.extend(head_data['SIM_REDSHIFT_CMB'][keep_mask])
                        sim_vpecs.extend(head_data['SIM_VPEC'][keep_mask])
                        sim_dlmags.extend(head_data['SIM_DLMU'][keep_mask])
                        sim_pkmjds.extend(head_data['SIM_PEAKMJD'][keep_mask])
                    if 'SIM_THETA' in head_data.dtype.names:
                        sim_thetas.extend(head_data['SIM_THETA'][keep_mask])
                        sim_AVs.extend(head_data['SIM_AV'][keep_mask])
                        sim_RVs.extend(head_data['SIM_RV'][keep_mask])
                    else:
                        sim_thetas.extend([-9.] * n_kept)
                        sim_AVs.extend([-9.] * n_kept)
                        sim_RVs.extend([-9.] * n_kept)

                    snr_per_obs = phot_df['flux'].values / phot_df['flux_err'].values
                    band_idx_per_obs = phot_df['band_indices'].values
                    t_per_obs = phot_df['t'].values

                    for sn_ind in np.where(keep_mask)[0]:
                        j0, j1 = sn_starts[sn_ind], sn_ends[sn_ind]
                        all_lcs.append(phot_df.iloc[j0:j1])
                        t_ranges.append((t_per_obs[j0:j1].min(), t_per_obs[j0:j1].max()))

                        sn_snr = snr_per_obs[j0:j1]
                        sn_bi = band_idx_per_obs[j0:j1]
                        i1 = int(np.argmax(sn_snr))
                        snrmax1 = sn_snr[i1]
                        keep2 = (sn_bi != sn_bi[i1])
                        if not keep2.any():
                            snrmax2 = -99
                            snrmax3 = -99
                        else:
                            sn_snr2 = sn_snr[keep2]
                            sn_bi2 = sn_bi[keep2]
                            i2 = int(np.argmax(sn_snr2))
                            snrmax2 = sn_snr2[i2]
                            keep3 = (sn_bi2 != sn_bi2[i2])
                            snrmax3 = float(np.max(sn_snr2[keep3])) if keep3.any() else -99
                        snrmax1s.append(snrmax1)
                        snrmax2s.append(snrmax2)
                        snrmax3s.append(snrmax3)
            else:  # If not FITS, assume text format
                # Check if sim or real data
                meta, lcdata = sncosmo.read_snana_ascii(os.path.join(data_dir, sn_list[0]), default_tablename='OBS')
                # Check if sim or real data
                self.sim = 'SIM_REDSHIFT_HELIO' in meta.keys()
                self.bayesn_sim = 'SIM_THETA' in meta.keys()
                zpt = meta.get('ZP_FLUXCAL', self.ZPT)  # header ZP overrides the configured default
                if zpt != self.ZPT:
                    print(f'Using ZP_FLUXCAL={zpt} from data header')
                self.ZPT = zpt
                # If real data, ignore sim_prescale
                if not self.sim:
                    args['njobtot'] = args['jobsplit'][1]
                for sn_ind, sn_file in tqdm(enumerate(sn_list), total=len(sn_list)):
                    if (sn_ind + 1 - args['jobid']) % args['njobtot'] != 0:
                        continue
                    meta, lcdata = sncosmo.read_snana_ascii(os.path.join(data_dir, sn_file), default_tablename='OBS')
                    data = lcdata['OBS'].to_pandas()
                    peak_mjd = meta[args['peakmjd_key']]
                    sn_name = meta['SNID']
                    if isinstance(sn_name, bytes):
                        sn_name = sn_name.decode('utf-8')
                    sn_name = str(sn_name)
                    if args['sncid_list'] is not None and sn_name not in args['sncid_list']:
                        continue
                    zhel = meta['REDSHIFT_HELIO'] + z_final_shift
                    zcmb = meta['REDSHIFT_FINAL'] + z_final_shift
                    zhel_err = meta.get('REDSHIFT_HELIO_ERR', 5e-4)  # Assume some low z error if not specified
                    zcmb_err = meta.get('REDSHIFT_FINAL_ERR', 5e-4)  # Assume some low z error if not specified
                    vpec, vpec_err = meta.get('VPEC', 0.), meta.get('VPEC_ERR', self.sigma_pec * 3e5)
                    zpec = np.sqrt((1 + vpec / c) / (1 - vpec / c)) - 1
                    zhd = (1 + zcmb) / (1 + zpec) - 1
                    # We deliberately don't include vpec error here, as BayeSN includes this elsewhere
                    data['t'] = (data.MJD - peak_mjd) / (1 + zhel)
                    # If filter not in map_dict, assume one-to-one mapping------
                    map_dict = args['map']
                    for f in data.BAND.unique():
                        if f not in map_dict.keys():
                            map_dict[f] = f
                    data['FLT'] = data.BAND.map(map_dict)

                    # Remove bands outside of filter coverage-------------------
                    for f in data.FLT.unique():
                        if zhel > (self.band_lim_dict[f][0] / l_min - 1) or zhel < (
                                self.band_lim_dict[f][1] / l_max - 1):
                            data = data[~data.FLT.isin([f])]
                    # Record all used bands-------------------------------------
                    for f in data.FLT.unique():
                        if f not in used_bands:
                            used_bands.append(f)
                            try:
                                used_band_dict[self.band_dict[f]] = len(used_bands) - 1
                            except KeyError:
                                raise KeyError(
                                    f'Filter {f} not present in BayeSN, check your filter mapping')
                    # ----------------------------------------------------------
                    data['band_indices'] = data.FLT.map(self.band_dict).map(used_band_dict)
                    data['zp'] = data.FLT.map(self.zp_dict)
                    data['flux'] = data['FLUXCAL']
                    data['flux_err'] = np.max(
                        np.array([data['FLUXCALERR'], args['error_floor'] * (np.log(10) / 2.5) * data['flux']]), axis=0)
                    data['MAG'] = self.ZPT - 2.5 * np.log10(data['flux'])
                    data['MAGERR'] = (2.5 / np.log(10)) * data['flux_err'] / data['flux']
                    data['redshift'] = zhel
                    data['redshift_error'] = zhel_err
                    data['MWEBV'] = meta.get('MWEBV', 0.)
                    data['MWEBV'] *= mwebv_scale
                    meta['MWEBV'] *= mwebv_scale #changes to data do not propagate to the output table, which is dependent on the meta value
                    data['MWEBV'] += mwebv_shift
                    meta['MWEBV'] += mwebv_shift
                    data['mass'] = meta.get('HOSTGAL_LOGMASS', -9.)
                    data['dist_mod'] = self.cosmo.distmod(zhd)
                    data['mask'] = 1
                    lc = data[
                        ['t', 'flux', 'flux_err', 'MAG', 'MAGERR', 'mass', 'band_indices', 'redshift',
                         'redshift_error', 'dist_mod', 'MWEBV', 'mask', 'MJD', 'FLT']]
                    lc = lc.dropna(subset=['flux', 'flux_err'])
                    lc = lc[(lc['t'] > tau_min) & (lc['t'] < tau_max)]
                    if lc.empty:  # Skip empty light curves, maybe they don't have any data in [-10, 40] days
                        continue
                    sne.append(sn_name)
                    peak_mjds.append(peak_mjd)
                    t_ranges.append((lc['t'].min(), lc['t'].max()))
                    n_obs.append(lc.shape[0])
                    all_lcs.append(lc)
                    # Set up FITRES table data
                    # (currently just uses second table, should improve for cases where there are multiple lc files)
                    sn_type.append(meta.get('TYPE', 0))
                    field.append(meta.get('FIELD', 'VOID'))
                    z_hels.append(zhel)
                    z_hel_errs.append(meta.get('REDSHIFT_HELIO_ERR', zhel_err))
                    z_hds.append(zhd)
                    z_hd_errs.append(meta.get('REDSHIFT_FINAL_ERR', zcmb_err))
                    vpecs.append(vpec)
                    vpec_errs.append(vpec_err)
                    mwebvs.append(meta.get('MWEBV', 0.))
                    host_logmasses.append(meta.get('HOSTGAL_LOGMASS', -9.))
                    host_logmass_errs.append(meta.get('HOSTGAL_LOGMASS_ERR', -9.))
                    nepoch.append(lc.shape[0])
                    if self.sim:
                        sim_gentypes.append(meta['SIM_GENTYPE'])
                        sim_template_ids.append(meta['SIM_TEMPLATE_INDEX'])
                        sim_libids.append(meta['SIM_LIBID'])
                        sim_zcmbs.append(meta['SIM_REDSHIFT_CMB'])
                        sim_vpecs.append(meta['SIM_VPEC'])
                        sim_dlmags.append(meta['SIM_DLMU'])
                        sim_pkmjds.append(meta['SIM_PEAKMJD'])
                    if self.bayesn_sim:
                        sim_thetas.append(meta['SIM_THETA'])
                        sim_AVs.append(meta['SIM_AV'])
                        sim_RVs.append(meta['SIM_RV'])
                    else:
                        sim_thetas.append(-9.)
                        sim_AVs.append(-9.)
                        sim_RVs.append(-9.)
                    snrmax1 = np.max(lc.flux / lc.flux_err)
                    lc_snr2 = lc[lc.band_indices != lc[(lc.flux / lc.flux_err) == snrmax1].band_indices.values[0]]
                    if lc_snr2.shape[0] == 0:
                        snrmax2 = -99
                        snrmax3 = -99
                    else:
                        snrmax2 = np.max(lc_snr2.flux / lc_snr2.flux_err)
                        lc_snr3 = lc_snr2[lc_snr2.band_indices !=
                                      lc_snr2[(lc_snr2.flux / lc_snr2.flux_err) == snrmax2].band_indices.values[0]]
                        if lc_snr3.shape[0] == 0:
                            snrmax3 = -99
                        else:
                            snrmax3 = np.max(lc_snr3.flux / lc_snr3.flux_err)
                    snrmax1s.append(snrmax1)
                    snrmax2s.append(snrmax2)
                    snrmax3s.append(snrmax3)
                self.survey = meta.get('SURVEY', 'NULL')
                self.survey_id = survey_dict.get(self.survey, 0)
            N_sn = len(all_lcs)
            if N_sn < 1:
                raise ValueError('No SNe included, perhaps you provided an sncid_list_file which does not '
                                 'match any of the SNIDs in the data?')
            N_obs = np.max(n_obs)
            N_col = all_lcs[0].shape[1] - 2
            all_data = np.zeros((N_sn, N_obs, N_col))
            distmods = self.cosmo.distmod(z_hds).value
            dist_mod_col = all_lcs[0].columns.get_loc('dist_mod')
            print('Saving light curves to standard grid...')
            if args['num_lcplot'] is None:
                num_lcplot = len(all_lcs)
            else:
                num_lcplot = args['num_lcplot']
            lcplot_rows = []
            mask_fill = 1.0 / np.sqrt(2 * np.pi)
            for i in tqdm(range(len(all_lcs))):
                lc = all_lcs[i]
                if i < num_lcplot:
                    save_lc = lc[['MJD', 'flux', 'flux_err', 'FLT']].copy()
                    save_lc.columns = ['MJD', 'FLUXCAL', 'FLUXCALERR', 'FLT']
                    save_lc.insert(loc=0, column='CID', value=sne[i])
                    lcplot_rows.append(save_lc)
                lc = lc.iloc[:, :-2]
                all_data[i, :lc.shape[0], :] = lc.values
                all_data[i, :lc.shape[0], dist_mod_col] = distmods[i]
                all_data[i, lc.shape[0]:, 2] = mask_fill
            lcplot_data = pd.concat(lcplot_rows, ignore_index=True) if lcplot_rows else pd.DataFrame()
            all_data = all_data.T
            # Prep FITRES table
            varlist = ["SN:"] * len(sne)
            idsurvey = [self.survey_id] * len(sne)
            snrmax1s, snrmax2s, snrmax3s = np.array(snrmax1s), np.array(snrmax2s), np.array(snrmax3s)
            t_ranges = np.array(t_ranges)
            if self.sim:
                table = QTable([varlist, sne, idsurvey, sn_type, field, z_hels, z_hel_errs, z_hds, z_hd_errs,
                                vpecs, vpec_errs, mwebvs, host_logmasses, host_logmass_errs, snrmax1s, snrmax2s,
                                snrmax3s, peak_mjds, nepoch, t_ranges[:, 0], t_ranges[:, 1], sim_gentypes,
                                sim_template_ids, sim_libids, sim_zcmbs, sim_vpecs, sim_dlmags,
                                sim_pkmjds, sim_thetas, sim_AVs, sim_RVs],
                               names=['VARNAMES:', 'CID', 'IDSURVEY', 'TYPE', 'FIELD', 'zHEL', 'zHELERR',
                                      'zHD', 'zHDERR', 'VPEC', 'VPECERR', 'MWEBV', 'HOST_LOGMASS', 'HOST_LOGMASS_ERR',
                                      'SNRMAX1', 'SNRMAX2', 'SNRMAX3', 'SEARCH_PEAKMJD', 'NEPOCH', 'TRESTMIN', 'TRESTMAX',
                                      'SIM_GENTYPE', 'SIM_TEMPLATE_INDEX',
                                      'SIM_LIBID', 'SIM_ZCMB', 'SIM_VPEC', 'SIM_DLMAG', 'SIM_PEAKMJD',
                                      'SIM_THETA', 'SIM_AV', 'SIM_RV'])
            else:
                table = QTable([varlist, sne, idsurvey, sn_type, field, z_hels, z_hel_errs, z_hds, z_hd_errs,
                                vpecs, vpec_errs, mwebvs, host_logmasses, host_logmass_errs, snrmax1s, snrmax2s,
                                snrmax3s, peak_mjds, nepoch, t_ranges[:, 0], t_ranges[:, 1]],
                               names=['VARNAMES:', 'CID', 'IDSURVEY', 'TYPE', 'FIELD', 'zHEL', 'zHELERR',
                                      'zHD', 'zHDERR', 'VPEC', 'VPECERR', 'MWEBV', 'HOST_LOGMASS', 'HOST_LOGMASS_ERR',
                                      'SNRMAX1', 'SNRMAX2', 'SNRMAX3', 'SEARCH_PEAKMJD', 'NEPOCH', 'TRESTMIN', 'TRESTMAX'])
            cut_dict = {}
            full_table = table.copy().to_pandas()
            full_table['DROP'] = ''
            param_convert_dict = {'REDSHIFT': 'zHD', 'SNRMAX': 'SNRMAX1'}
            for param_cut, cuts in args['lc_cuts'].items():
                param = param_cut[7:].upper()
                param = param_convert_dict.get(param, param)
                low_cut, up_cut = cuts.split(' ')
                low_cut, up_cut = float(low_cut), float(up_cut)
                if param == 'NFILT_SNRMAX':
                    param = f'SNRMAX{int(low_cut)}'
                    if low_cut > 3:
                        raise NotImplementedError('Only SNRMAX1, SNRMAX2 and SNRMAX3 are stored, currently only '
                                                  'lower cut values of 1, 2 or 3 are possible')
                keep = (table[param] > low_cut) & (table[param] < up_cut)
                drop = (1 - keep).sum()
                full_table.loc[full_table['CID'].isin(table[~keep]['CID']), 'DROP'] = param_cut
                all_data = all_data[..., keep]
                table = table[keep]
                cut_dict[param_cut] = drop
            print(cut_dict)
            print(full_table[['SNRMAX1', 'SNRMAX2', 'SNRMAX3', 'SEARCH_PEAKMJD', 'NEPOCH', 'TRESTMIN', 'TRESTMAX', 'DROP']])
            self.fitres_table = table
            self.all_table = full_table
            t = all_data[0, ...]
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = spline_coeffs_irr_vec(t, np.asarray(self.tau_knots), np.asarray(self.KD_t)).reshape(
                (*keep_shape, self.tau_knots.shape[0]), order='F').transpose(1, 2, 0)
            flux_data = all_data[[0, 1, 2, 5, 6, 7, 8, 9, 10, 11], ...]
            mag_data = all_data[[0, 3, 4, 5, 6, 7, 8, 9, 10, 11], ...]
            if 'training' in args['mode'].lower():
                # Mask out negative fluxes, only for mag data--------------------------
                for i in range(len(all_lcs)):
                    mag_data[:2, (flux_data[1, ...] <= 0)] = 0  # Mask out photometry
                    mag_data[4, (flux_data[1, ...] <= 0)] = 0  # Mask out band
                    mag_data[-1, (flux_data[1, ...] <= 0)] = 0  # Set mask row
                    mag_data[2, (flux_data[1, ...] <= 0)] = 1 / jnp.sqrt(2 * np.pi)
                # ---------------------------------------------------------------------
                self.data = device_put(mag_data)
            else:
                self.data = device_put(flux_data)
            self.sn_list = sne
            self.J_t = device_put(J_t)
            self.used_band_inds = jnp.array([self.band_dict[f] for f in used_bands])
            self.used_band_dict = used_band_dict
            self.zps = self.zps[self.used_band_inds]
            self.offsets = self.offsets[self.used_band_inds]
            self.zp_moments = self.zp_moments[self.used_band_inds]
            self.band_weights = self._calculate_band_weights(self.data[-5, 0, :], self.data[-2, 0, :])
            self.peak_mjds = self.fitres_table['SEARCH_PEAKMJD']
            self.lcplot_data = lcplot_data
        else:
            table_path = os.path.join(args['data_root'], args['data_table'])
            sn_list = pd.read_csv(table_path, comment='#', sep=r'\s+')
            n_obs = []

            all_lcs = []
            t_ranges = []
            # For FITRES table
            idsurvey, sn_type, field, cutflag_snana, z_hels, z_hel_errs, z_hds, z_hd_errs = [], [], [], [], [], [], [], []
            snrmax1s, snrmax2s, snrmax3s = [], [], []
            vpecs, vpec_errs, mwebvs, host_logmasses, host_logmass_errs = [], [], [], [], []
            # --------
            used_bands, used_band_dict = ['NULL_BAND'], {0: 0}
            sne, peak_mjds = [], []
            zpt_seen = None
            print('Reading light curves...')
            for i in tqdm(range(sn_list.shape[0])):
                row = sn_list.iloc[i]
                sn_files = row.files.split(',')
                sn_lc_parts = []
                sn = row.SNID
                if isinstance(sn, bytes):
                    sn = sn.decode('utf-8')
                sn = str(sn)
                if args['sncid_list'] is not None and sn not in args['sncid_list']:
                    continue
                data_root = args['data_root']
                for file in sn_files:
                    meta, lcdata = sncosmo.read_snana_ascii(os.path.join(data_root, file), default_tablename='OBS')
                    if zpt_seen is None:  # read the FLUXCAL zeropoint once, from the first file's header
                        zpt = meta.get('ZP_FLUXCAL', self.ZPT)
                        if zpt != self.ZPT:
                            print(f'Using ZP_FLUXCAL={zpt} from data header')
                        zpt_seen = self.ZPT = zpt
                    data = lcdata['OBS'].to_pandas()
                    if 'SEARCH_PEAKMJD' in sn_list.columns:
                        peak_mjd = row.SEARCH_PEAKMJD
                    else:
                        peak_mjd = meta['SEARCH_PEAKMJD']
                    if 'BAND' in data.columns:  # This column can have different names which can be confusing, let's
                                                # just rename it so it's always the same
                        data = data.rename(columns={'BAND': 'FLT'})
                    data = data[~data.FLT.isin(args['drop_bands'])]  # Skip certain bands
                    zhel = meta['REDSHIFT_HELIO'] + z_final_shift
                    data['t'] = (data.MJD - peak_mjd) / (1 + zhel)
                    # If filter not in map_dict, assume one-to-one mapping------
                    map_dict = args['map']
                    for f in data.FLT.unique():
                        if f not in map_dict.keys():
                            map_dict[f] = f
                    data['FLT'] = data.FLT.map(map_dict)
                    # Remove bands outside of filter coverage-------------------
                    for f in data.FLT.unique():
                        if zhel > (self.band_lim_dict[f][0] / l_min - 1) or zhel < (
                                self.band_lim_dict[f][1] / l_max - 1):
                            data = data[~data.FLT.isin([f])]
                    # Record all used bands-------------------------------------
                    for f in data.FLT.unique():
                        if f not in used_bands:
                            used_bands.append(f)
                            try:
                                used_band_dict[self.band_dict[f]] = len(used_bands) - 1
                            except KeyError:
                                raise KeyError(
                                    f'Filter {f} not present in BayeSN, check your filter mapping')
                    # ----------------------------------------------------------
                    data['band_indices'] = data.FLT.map(self.band_dict).map(used_band_dict)
                    data['zp'] = data.FLT.map(self.zp_dict)
                    data['flux'] = data['FLUXCAL']
                    data['flux_err'] = np.max(np.array([data['FLUXCALERR'], args['error_floor'] * (np.log(10) / 2.5) * data['flux']]), axis=0)
                    data['MAG'] = self.ZPT - 2.5 * np.log10(data['flux'])
                    data['MAGERR'] = (2.5 / np.log(10)) * data['flux_err'] / data['flux']
                    data['redshift'] = zhel
                    data['redshift_error'] = row.REDSHIFT_CMB_ERR
                    data['MWEBV'] = meta.get('MWEBV', 0.)
                    data['MWEBV'] *= mwebv_scale
                    meta['MWEBV'] *= mwebv_scale #changes to data do not propagate to the output table, which is dependent on the meta value
                    data['MWEBV'] += mwebv_shift
                    meta['MWEBV'] += mwebv_shift
                    data['mass'] = meta.get('HOSTGAL_LOGMASS', -9.)
                    data['dist_mod'] = 0.0  # filled in batch after the read loop
                    data['mask'] = 1
                    lc = data[
                        ['t', 'flux', 'flux_err', 'MAG', 'MAGERR', 'mass', 'band_indices', 'redshift', 'redshift_error',
                         'dist_mod', 'MWEBV', 'mask', 'MJD', 'FLT']]
                    lc = lc.dropna(subset=['flux', 'flux_err'])
                    lc = lc[(lc['t'] > tau_min) & (lc['t'] < tau_max)]
                    sn_lc_parts.append(lc)
                sn_lc = pd.concat(sn_lc_parts, ignore_index=True)
                sne.append(sn)
                peak_mjds.append(peak_mjd)
                t_ranges.append((lc['t'].min(), lc['t'].max()))
                n_obs.append(lc.shape[0])
                all_lcs.append(sn_lc)
                # Set up FITRES table data
                # (currently just uses second table, should improve for cases where there are multiple lc files)
                idsurvey.append(meta.get('IDSURVEY', 'NULL'))
                sn_type.append(meta.get('TYPE', 0))
                field.append(meta.get('FIELD', 'NULL'))
                cutflag_snana.append(meta.get('CUTFLAG_SNANA', 'NULL'))
                z_hels.append(zhel)
                z_hel_errs.append(meta.get('REDSHIFT_HELIO_ERR', row.REDSHIFT_CMB_ERR))
                z_hds.append(row.REDSHIFT_CMB + z_final_shift)
                z_hd_errs.append(row.REDSHIFT_CMB_ERR)
                vpecs.append(meta.get('VPEC', 0.))
                vpec_errs.append(meta.get('VPEC_ERR', self.sigma_pec))
                mwebvs.append(meta.get('MWEBV', 0.))
                host_logmasses.append(meta.get('HOSTGAL_LOGMASS', -9.))
                host_logmass_errs.append(meta.get('HOSTGAL_LOGMASS_ERR', -9.))
                snrmax1 = np.max(lc.flux / lc.flux_err)
                lc_snr2 = lc[lc.band_indices != lc[(lc.flux / lc.flux_err) == snrmax1].band_indices.values[0]]
                if lc_snr2.shape[0] == 0:
                    snrmax2 = -99
                    snrmax3 = -99
                else:
                    snrmax2 = np.max(lc_snr2.flux / lc_snr2.flux_err)
                    lc_snr3 = lc_snr2[lc_snr2.band_indices !=
                                      lc_snr2[(lc_snr2.flux / lc_snr2.flux_err) == snrmax2].band_indices.values[0]]
                    if lc_snr3.shape[0] == 0:
                        snrmax3 = -99
                    else:
                        snrmax3 = np.max(lc_snr3.flux / lc_snr3.flux_err)
                snrmax1s.append(snrmax1)
                snrmax2s.append(snrmax2)
                snrmax3s.append(snrmax3)
            N_sn = len(all_lcs)  # SNe actually read, which is fewer than the table when a CID list is given
            if len(n_obs) < 1:
                raise ValueError('No SNe included, perhaps you provided an sncid_list_file which does not '
                                 'match any of the SNIDs in the data?')
            N_obs = np.max(n_obs)
            N_col = lc.shape[1] - 2
            all_data = np.zeros((N_sn, N_obs, N_col))
            distmods = self.cosmo.distmod(z_hds).value
            dist_mod_col = all_lcs[0].columns.get_loc('dist_mod')
            print('Saving light curves to standard grid...')
            lcplot_rows = []
            mask_fill = 1.0 / np.sqrt(2 * np.pi)
            for i in tqdm(range(len(all_lcs))):
                lc = all_lcs[i]
                save_lc = lc[['MJD', 'flux', 'flux_err', 'FLT']].copy()
                save_lc.columns = ['MJD', 'FLUXCAL', 'FLUXCALERR', 'FLT']
                save_lc.insert(loc=0, column='CID', value=sne[i])
                lcplot_rows.append(save_lc)
                lc = lc.iloc[:, :-2]
                all_data[i, :lc.shape[0], :] = lc.values
                all_data[i, :lc.shape[0], dist_mod_col] = distmods[i]
                all_data[i, lc.shape[0]:, 2] = mask_fill
                # all_data[i, lc.shape[0]:, 3] = 10  # Arbitrarily set all masked points to H-band
            lcplot_data = pd.concat(lcplot_rows, ignore_index=True)
            all_data = all_data.T
            t = all_data[0, ...]
            keep_shape = t.shape
            t = t.flatten(order='F')
            J_t = spline_coeffs_irr_vec(t, np.asarray(self.tau_knots), np.asarray(self.KD_t)).reshape(
                (*keep_shape, self.tau_knots.shape[0]), order='F').transpose(1, 2, 0)
            flux_data = all_data[[0, 1, 2, 5, 6, 7, 8, 9, 10, 11], ...]
            mag_data = all_data[[0, 3, 4, 5, 6, 7, 8, 9, 10, 11], ...]
            # Mask out negative fluxes, only for mag data--------------------------
            for i in range(len(all_lcs)):
                mag_data[:2, (flux_data[1, ...] <= 0)] = 0  # Mask out photometry
                mag_data[4, (flux_data[1, ...] <= 0)] = 0  # Mask out band
                mag_data[-1, (flux_data[1, ...] <= 0)] = 0  # Set mask row
                mag_data[2, (flux_data[1, ...] <= 0)] = 1 / jnp.sqrt(2 * np.pi)
            # ---------------------------------------------------------------------
            self.sn_list = sne
            if 'training' in args['mode'].lower():
                self.data = device_put(mag_data)
            else:
                self.data = device_put(flux_data)
            self.J_t = device_put(J_t)
            self.used_band_inds = jnp.array([self.band_dict[f] for f in used_bands])
            self.used_band_dict = used_band_dict
            self.zps = self.zps[self.used_band_inds]
            self.offsets = self.offsets[self.used_band_inds]
            self.zp_moments = self.zp_moments[self.used_band_inds]
            self.band_weights = self._calculate_band_weights(self.data[-5, 0, :], self.data[-2, 0, :])
            self.peak_mjds = np.array(peak_mjds)
            self.lcplot_data = lcplot_data

            # Prep FITRES table
            varlist = ["SN:"] * len(sne)
            snrmax1s, snrmax2s, snrmax3s = np.array(snrmax1s), np.array(snrmax2s), np.array(snrmax3s)
            snrmax1s, snrmax2s, snrmax3s = np.around(snrmax1s, 2), np.around(snrmax2s, 2), np.around(snrmax3s, 2)
            table = QTable([varlist, sne, idsurvey, sn_type, field, z_hels, z_hel_errs, z_hds, z_hd_errs,
                            vpecs, vpec_errs, mwebvs, host_logmasses, host_logmass_errs, snrmax1s, snrmax2s, snrmax3s],
                           names=['VARLIST:', 'CID', 'IDSURVEY', 'TYPE', 'FIELD', 'zHEL', 'zHELERR', 'zHD',
                                  'zHDERR', 'VPEC', 'VPECERR', 'MWEBV', 'HOST_LOGMASS', 'HOST_LOGMASS_ERR', 'SNRMAX1',
                                  'SNRMAX2', 'SNRMAX3'])
            self.fitres_table = table

    def simulate_spectrum(self, t, N, dl=10, z=0, mu=0, ebv_mw=0, RV=None, logM=None, del_M=None, AV=None, theta=None,
                          eps=None):
        """
        Simulates spectra for given parameter values in the observer-frame. If parameter values are not set, model
        priors will be sampled.

        Parameters
        ----------
        t: array-like
            Set of t values to simulate spectra at
        N: int
            Number of separate objects to simulate spectra for
        dl: float, optional
            Wavelength spacing for simulated spectra in rest-frame. Default is 10 AA
        z: float or array-like, optional
            Redshift to simulate spectra at, affecting observer-frame wavelengths and reducing spectra by factor of
            (1+z). Defaults to 0. If passing an array-like object, there must be a corresponding value for each of the N
            simulated objects. If a float is passed, the same redshift will be used for all objects.
        mu: float, array-like or str, optional
            Distance modulus to simulate spectra at. Defaults to 0. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. If set to 'z', distance moduli corresponding to the redshift values passed in the default
            model cosmology will be used.
        ebv_mw: float or array-like, optional
            Milky Way E(B-V) values for simulated spectra. Defaults to 0. If passing an array-like object, there must be
            a corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects.
        RV: float or array-like, optional
            RV values for host extinction curves for simulated spectra. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the global RV value for the BayeSN model loaded when
            initialising SEDmodel will be used.
        logM: float or array-like, optional
            Currently unused, will be implemented when split models are included
        del_M: float or array-like, optional
            Grey offset del_M value to be used for each SN. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the prior distribution will be sampled for each object.
        AV: float or array-like, optional
            Host extinction RV value to be used for each SN. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the prior distribution will be sampled for each object.
        theta: float or array-like, optional
            Theta value to be used for each SN. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the prior distribution will be sampled for each object.
        eps: array-like or int, optional
            Epsilon values to be used for each SN. If passing a 2d array, this must be of shape (l_knots, tau_knots)
            and will be used for each SN generated. If passing a 3d array, this must be of shape (N, l_knots, tau_knots)
            and provide an epsilon value for each generated SN. You can also pass 0, in which case an array of zeros of
            shape (N, l_knots, tau_knots) will be used and epsilon is effectively turned off. Defaults to None, in which
            case the prior distribution will be sampled for each object.

        Returns
        -------

        l_o: array-like
            Array of observer-frame wavelength values
        spectra: array-like
            Array of simulated spectra
        param_dict: dict
            Dictionary of corresponding parameter values for each simulated object

        """
        if del_M is None:
            del_M = self.sample_del_M(N)
        else:
            del_M = np.array(del_M)
            if len(del_M.shape) == 0:
                del_M = del_M.repeat(N)
            elif del_M.shape[0] != N:
                raise ValueError('If not providing a scalar del_M value, array must be of same length as the number of '
                                 'objects to simulate, N')
        if AV is None:
            AV = self.sample_AV(N)
        else:
            AV = np.array(AV)
            if len(AV.shape) == 0:
                AV = AV.repeat(N)
            elif AV.shape[0] != N:
                raise ValueError('If not providing a scalar AV value, array must be of same length as the number of '
                                 'objects to simulate, N')
        if theta is None:
            theta = self.sample_theta(N)
        else:
            theta = np.array(theta)
            if len(theta.shape) == 0:
                theta = theta.repeat(N)
            elif theta.shape[0] != N:
                raise ValueError('If not providing a scalar theta value, array must be of same length as the number of '
                                 'objects to simulate, N')
        if eps is None:
            eps = self.sample_epsilon(N)
        else:
            eps = np.array(eps)
            if len(eps.shape) == 0:
                if eps == 0:
                    eps = np.zeros((N, self.l_knots.shape[0], self.tau_knots.shape[0]))
                else:
                    raise ValueError(
                        'For epsilon, please pass an array-like object of shape (N, l_knots, tau_knots). The only scalar '
                        'value accepted is 0, which will effectively remove the effect of epsilon')
            elif len(eps.shape) == 2 and eps.shape[0] == self.l_knots.shape[0] and eps.shape[1] == self.tau_knots.shape[
                0]:
                eps = eps[None, ...].repeat(N, axis=0)
            elif len(eps.shape) != 3 or eps.shape[0] != N or eps.shape[1] != self.l_knots.shape[0] or eps.shape[2] != \
                    self.tau_knots.shape[0]:
                raise ValueError('For epsilon, please pass an array-like object of shape (N, l_knots, tau_knots)')
        ebv_mw = np.array(ebv_mw)
        if len(ebv_mw.shape) == 0:
            ebv_mw = ebv_mw.repeat(N)
        elif ebv_mw.shape[0] != N:
            raise ValueError(
                'For ebv_mw, either pass a single scalar value or an array of values for each of the N simulated objects')
        if RV is None:
            RV = self.RV
        RV = np.array(RV)
        if len(RV.shape) == 0:
            RV = RV.repeat(N)
        elif RV.shape[0] != N:
            raise ValueError(
                'For RV, either pass a single scalar value or an array of values for each of the N simulated objects')
        z = np.array(z)
        if len(z.shape) == 0:
            z = z.repeat(N)
        elif z.shape[0] != N:
            raise ValueError(
                'For z, either pass a single scalar value or an array of values for each of the N simulated objects')
        mu = np.array(mu)
        if len(mu.shape) == 0:
            mu = mu.repeat(N)
        elif mu.shape[0] != N:
            raise ValueError(
                'For mu, either pass a single scalar value or an array of values for each of the N simulated objects')
        param_dict = {
            'del_M': del_M,
            'AV': AV,
            'theta': theta,
            'eps': eps,
            'z': z,
            'mu': mu,
            'ebv_mw': ebv_mw,
            'RV': RV
        }
        l_r = np.arange(min(self.l_knots), max(self.l_knots) + dl, dl, dtype=float)
        l_r = l_r[l_r <= max(self.l_knots)]
        l_o = l_r[None, ...].repeat(N, axis=0) * (1 + z[:, None])

        self.model_wave = l_r
        self.uv_ind1 = self.model_wave < 2700  # Need to use separate UV term for F99 law below 2700AA
        self.uv_ind2 = (self.model_wave < 2700) & ((1e4 / self.model_wave) >= 5.9)
        self.uv_ind3 = ((1e4 / self.model_wave[self.uv_ind1]) >= 5.9)
        self.uv_x = 1e4 / self.model_wave[self.uv_ind1]
        KD_l = invKD_irr(self.l_knots)
        self.J_l_T = device_put(spline_coeffs_irr(self.model_wave, self.l_knots, KD_l))
        KD_x = invKD_irr(self.xk)
        self.M_fitz_block = device_put(spline_coeffs_irr(1e4 / self.model_wave, self.xk, KD_x))
        self._load_hsiao_template()

        t = jnp.array(t)
        t = jnp.repeat(t[..., None], N, axis=1)
        hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
        keep_shape = t.shape
        t = t.flatten(order='F')
        map = jax.vmap(self.spline_coeffs_irr_step, in_axes=(0, None, None))
        J_t = map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]), order='F').transpose(1,2,0)
        spectra = self.get_spectra(theta, AV, self.W0, self.W1, eps, RV, J_t, hsiao_interp)

        # Host extinction
        host_ext = np.zeros((N, l_r.shape[0], 1))
        for i in range(N):
            host_ext[i, :, 0] = extinction.fitzpatrick99(l_r, AV[i], RV[i])

        # MW extinction
        mw_ext = np.zeros((N, l_o.shape[1], 1))
        for i in range(N):
            mw_ext[i, :, 0] = extinction.fitzpatrick99(l_o[i, ...], 3.1 * ebv_mw[i], 3.1)

        return l_o, spectra, param_dict

    def simulate_light_curve(self, t, N, bands, yerr=0, err_type='mag', z=0, zerr=1e-4, mu=0, ebv_mw=0, RV=None,
                             logM=None, tmax=0, del_M=None, AV=None, theta=None, eps=None, mag=True, write_to_files=False,
                             output_dir=None):
        """
        Simulates light curves from the BayeSN model in either mag or flux space. and saves them to SNANA-format text
        files if requested

        Parameters
        ----------
        t: array-like
            Set of t values to simulate spectra at. If len(t) == len(bands), will assume that the t values
            correspond to the bands. Otherwise, will simulate photometry at each value of t for each band.
        N: int
            Number of separate objects to simulate spectra for
        bands: array-like
            List of bands in which to simulate photometry. If len(t) == len(bands), will assume that the t values
            correspond to the bands. Otherwise, will simulate photometry at each value of t for each band.
        yerr: float or array-like, optional
            Uncertainties for each data point, simulated light curves will be randomised assuming a Gaussian uncertainty
            around the true values. Can be either a float, meaning that the same value will be used for each data point,
            a 1d array of length equal to each light curve, meaning that these values will be used for each simulated
            light curve, or a 2d array of shape (N, light curve length) allowing you to specify each individual error.
            Defaults to 0, meaning that exact model photometry will be returned.
        err_type: str
            Specifies which type of error you are passing, either 'mag' or 'flux'. Defaults to 'mag', meaning that this
            is in mag units. If you want to simulate fluxes and pass a mag error, it will be converted to a flux error.
        z: float or array-like, optional
            Redshift to simulate spectra at, affecting observer-frame wavelengths and reducing spectra by factor of
            (1+z). Defaults to 0. If passing an array-like object, there must be a corresponding value for each of the N
            simulated objects. If a float is passed, the same redshift will be used for all objects.
        zerr: float, optional
            Error on spectroscopic redshifts, only needed when saving to SNANA-format light curve files
        mu: float, array-like or str, optional
            Distance modulus to simulate spectra at. Defaults to 0. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. If set to 'z', distance moduli corresponding to the redshift values passed in the default
            model cosmology will be used. Technically these are heliocentric redshifts rather than Hubble diagram
            redshifts so won't be perfect, but can be useful sometimes.
        ebv_mw: float or array-like, optional
            Milky Way E(B-V) values for simulated spectra. Defaults to 0. If passing an array-like object, there must be
            a corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects.
        RV: float or array-like, optional
            RV values for host extinction curves for simulated spectra. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the global RV value for the BayeSN model loaded when
            initialising SEDmodel will be used.
        logM: float or array-like, optional
            Currently unused, will be implemented when split models are included
        tmax: float or array-like, optional
            Time of maximum in rest-frame days, useful for plotting light curve fits with free tmax. Defaults to 0, i.e.
            the simulated time of maximum will be at 0 days. If a float is passed, the same value will be used
            for all objects.
        del_M: float or array-like, optional
            Grey offset del_M value to be used for each SN. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the prior distribution will be sampled for each object.
        AV: float or array-like, optional
            Host extinction RV value to be used for each SN. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the prior distribution will be sampled for each object.
        theta: float or array-like, optional
            Theta value to be used for each SN. If passing an array-like object, there must be a
            corresponding value for each of the N simulated objects. If a float is passed, the same value will be used
            for all objects. Defaults to None, in which case the prior distribution will be sampled for each object.
        eps: array-like or int, optional
            Epsilon values to be used for each SN. If passing a 2d array, this must be of shape (l_knots, tau_knots)
            and will be used for each SN generated. If passing a 3d array, this must be of shape (N, l_knots, tau_knots)
            and provide an epsilon value for each generated SN. You can also pass 0, in which case an array of zeros of
            shape (N, l_knots, tau_knots) will be used and epsilon is effectively turned off. Defaults to None, in which
            case the prior distribution will be sampled for each object.
        mag: Bool, optional
            Determines whether returned values are mags or fluxes
        write_to_files: Bool, optional
            Determines whether to save simulated light curves to SNANA-format light curve files, defaults to False
        output_dir: str, optional
            Path to output directory to save simulated SNANA-format files, onl required if write_to_files=True

        Returns
        -------
        data: array-like
            Array containing simulated flux or mag values
        yerr: array-like
            Aray containing corresponding errors for each data point
        param_dict: dict
            Dictionary of corresponding parameter values for each simulated object

        """
        if del_M is None:
            del_M = self.sample_del_M(N)
        else:
            del_M = np.array(del_M)
            if len(del_M.shape) == 0:
                del_M = del_M.repeat(N)
            elif del_M.shape[0] != N:
                raise ValueError('If not providing a scalar del_M value, array must be of same length as the number of '
                                 'objects to simulate, N')
        if AV is None:
            AV = self.sample_AV(N)
        else:
            AV = np.array(AV)
            if len(AV.shape) == 0:
                AV = AV.repeat(N)
            elif AV.shape[0] != N:
                raise ValueError('If not providing a scalar AV value, array must be of same length as the number of '
                                 'objects to simulate, N')
        if theta is None:
            theta = self.sample_theta(N)
        else:
            theta = np.array(theta)
            if len(theta.shape) == 0:
                theta = theta.repeat(N)
            elif theta.shape[0] != N:
                raise ValueError('If not providing a scalar theta value, array must be of same length as the number of '
                                 'objects to simulate, N')
        if eps is None:
            eps = self.sample_epsilon(N)
        elif len(np.array(eps).shape) == 0:
            eps = np.array(eps)
            if eps == 0:
                eps = np.zeros((N, self.l_knots.shape[0], self.tau_knots.shape[0]))
            else:
                raise ValueError(
                    'For epsilon, please pass an array-like object of shape (N, l_knots, tau_knots). The only scalar '
                    'value accepted is 0, which will effectively remove the effect of epsilon')
        elif len(eps.shape) != 3 or eps.shape[0] != N or eps.shape[1] != self.l_knots.shape[0] or eps.shape[2] != \
                self.tau_knots.shape[0]:
            raise ValueError('For epsilon, please pass an array-like object of shape (N, l_knots, tau_knots)')
        ebv_mw = np.array(ebv_mw)
        if len(ebv_mw.shape) == 0:
            ebv_mw = ebv_mw.repeat(N)
        elif ebv_mw.shape[0] != N:
            raise ValueError(
                'For ebv_mw, either pass a single scalar value or an array of values for each of the N simulated objects')
        tmax = np.array(tmax)
        if len(tmax.shape) == 0:
            tmax = tmax.repeat(N)
        elif tmax.shape[0] != N:
            raise ValueError('If not providing a scalar tmax value, array must be of same length as the number of '
                             'objects to simulate, N')
        if RV is None:
            RV = self.RV
        RV = np.array(RV)
        if len(RV.shape) == 0:
            RV = RV.repeat(N)
        elif RV.shape[0] != N:
            raise ValueError(
                'For RV, either pass a single scalar value or an array of values for each of the N simulated objects')
        z = np.array(z)
        if len(z.shape) == 0:
            z = z.repeat(N)
        elif z.shape[0] != N:
            raise ValueError(
                'For z, either pass a single scalar value or an array of values for each of the N simulated objects')
        if type(mu) == str and mu == 'z':
            mu = self.cosmo.distmod(z).value
        else:
            mu = np.array(mu)
            if len(mu.shape) == 0:
                mu = mu.repeat(N)
            elif mu.shape[0] != N:
                raise ValueError(
                    'For mu, either pass a single scalar value or an array of values for each of the N simulated objects')
        param_dict = {
            'del_M': del_M,
            'AV': AV,
            'theta': theta,
            'eps': eps,
            'z': z,
            'mu': mu,
            'ebv_mw': ebv_mw,
            'RV': RV
        }

        if t.shape[0] == np.array(bands).shape[0]:
            band_indices = np.array([self.band_dict[band] for band in bands])
            band_indices = band_indices[:, None].repeat(N, axis=1).astype(int)
        else:
            t = jnp.array(t)
            num_per_band = t.shape[0]
            num_bands = len(bands)
            band_indices = np.zeros(num_bands * num_per_band)
            t = t[:, None].repeat(num_bands, axis=1).flatten(order='F')
            for i, band in enumerate(bands):
                if band not in self.band_dict.keys():
                    raise ValueError(f'{band} is present in filters yaml file')
                band_indices[i * num_per_band: (i + 1) * num_per_band] = self.used_band_dict[self.band_dict[band]]
            band_indices = band_indices[:, None].repeat(N, axis=1).astype(int)
        mask = np.ones_like(band_indices)
        if self.band_weights is None:
            band_weights = self._calculate_band_weights(z, ebv_mw)
        else:
            band_weights = self.band_weights
        t = jnp.repeat(t[..., None], N, axis=1)
        t = t - tmax[None, :]
        hsiao_interp = jnp.array([19 + jnp.floor(t), 19 + jnp.ceil(t), jnp.remainder(t, 1)])
        keep_shape = t.shape
        t = t.flatten(order='F')
        map = jax.vmap(self.spline_coeffs_irr_step, in_axes=(0, None, None))
        J_t = map(t, self.tau_knots, self.KD_t).reshape((*keep_shape, self.tau_knots.shape[0]), order='F').transpose(1,
                                                                                                                     2,
                                                                                                                     0)
        t = t.reshape(keep_shape, order='F')
        if mag:
            data = self.get_mag_batch(self.M0, theta, AV, self.W0, self.W1, eps, mu + del_M, RV, band_indices, mask, J_t,
                                      hsiao_interp, band_weights)
        else:
            data = self.get_flux_batch(self.M0, theta, AV, self.W0, self.W1, eps, mu + del_M, RV, band_indices, mask, J_t,
                                       hsiao_interp, band_weights)
        # Apply error if specified
        yerr = jnp.array(yerr)
        if err_type == 'mag' and not mag:
            yerr = yerr * (np.log(10) / 2.5) * data
        if len(yerr.shape) == 0:  # Single error for all data points
            yerr = np.ones_like(data) * yerr
        elif len(yerr.shape) == 1:
            assert data.shape[0] == yerr.shape[0], f'If passing a 1d array, shape of yerr must match number of ' \
                                                   f'simulated data points per objects, {data.shape[0]}'
            yerr = np.repeat(yerr[..., None], N, axis=1)
        else:
            assert data.shape == yerr.shape, f'If passing a 2d array, shape of yerr must match generated data shape' \
                                             f' of {data.shape}'
        data = np.random.normal(data, yerr)

        if write_to_files and mag:
            if output_dir is None:
                raise ValueError('If writing to SNANA files, please provide an output directory')
            if not os.path.exists(output_dir):
                os.mkdir(output_dir)
            sn_names, sn_files = [], []
            for i in range(N):
                sn_name = f'{i}'
                sn_t, sn_mag, sn_mag_err, sn_z, sn_ebv_mw = t[:, i], data[:, i], yerr[:, i], z[i], ebv_mw[i]
                sn_t = sn_t * (1 + sn_z)
                sn_tmax = 0
                sn_flt = [self.inv_band_dict[f] for f in band_indices[:, i]]
                sn_file = write_snana_lcfile(output_dir, sn_name, sn_t, sn_flt, sn_mag, sn_mag_err, sn_tmax, sn_z, sn_z,
                                             zerr, sn_ebv_mw)
                sn_names.append(sn_name)
                sn_files.append(sn_file)
        elif write_to_files:
            raise ValueError('If writing to SNANA files, please generate mags')
        return data, yerr, param_dict

    def sample_del_M(self, N):
        """
        Samples grey offset del_M from model prior

        Parameters
        ----------
        N: int
            Number of objects to sample for

        Returns
        -------
        del_M: array-like
            Sampled del_M values

        """
        del_M = np.random.normal(0, self.sigma0, N)
        return del_M

    def sample_AV(self, N):
        """
        Samples AV from model prior

        Parameters
        ----------
        N: int
            Number of objects to sample for

        Returns
        -------
        AV: array-like
            Sampled AV values

        """
        AV = np.random.exponential(self.tauA, N)
        return AV

    def sample_theta(self, N):
        """
        Samples theta from model prior

        Parameters
        ----------
        N: int
            Number of objects to sample for

        Returns
        -------
        theta: array-like
            Sampled theta values

        """
        theta = np.random.normal(0, 1, N)
        return theta

    def sample_epsilon(self, N):
        """
        Samples epsilon from model prior

        Parameters
        ----------
        N: int
            Number of objects to sample for

        Returns
        -------
        eps_full: array-like
            Sampled epsilon values
        """
        N_knots_sig = (self.l_knots.shape[0] - 2) * self.tau_knots.shape[0]
        eps_mu = jnp.zeros(N_knots_sig)
        eps_tform = np.random.multivariate_normal(eps_mu, np.eye(N_knots_sig), N)
        eps_tform = eps_tform.T
        eps = np.matmul(self.L_Sigma, eps_tform)
        eps = eps.T
        eps = np.reshape(eps, (N, self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
        eps_full = np.zeros((N, self.l_knots.shape[0], self.tau_knots.shape[0]))
        eps_full[:, 1:-1, :] = eps
        return eps_full

    def get_flux_from_chains(self, t, bands, chains, zs, ebv_mws, mag=True, num_samples=None, num_sne=None, mean=False):
        """
        Returns model photometry for posterior samples from BayeSN fits, which can be used to make light curve fit
        plots.

        Parameters
        ----------
        t: array-like
            Array of phases to evaluate model photometry at
        bands: array-like
            List of bandpasses to evaluate model photometry in. Photometry will be
        chain_path: str
            Path to file containing BayeSN fitting posterior samples you wish to obtain photometry for
        zs: array-like
            Array of heliocentric redshifts corresponding to the SNe you are obtaining model fit light curves for.
        ebv_mws: array-like
            Array containing Milky Way extincion values corresponding to the SNe you are obtaining model fit light
            curves for.
        mag: Bool, optional
            Boolean to specify whether you want magnitude or flux data. If True, magnitudes will be returned. If False,
            flux densities (f_lambda) will be returned. Default to True i.e. mag data.
        num_samples: int, optional
            An optional keyword argument to specify the number of posterior samples you wish to obtain photometry for.
            Might be useful in testing if you are looking at lots of SNe, as otherwise this function will take a while
            to generate e.g. photometry for 1000 posterior samples across 1000 SNe. Default to None, meaning that
            photometry will be calculated for all posterior samples in chains provided.

        Returns
        -------

        flux_grid: jax.numpy.array
            Array of shape (number of SNe, number of posterior samples, number of bands, number of phases to evaluate),
            containing photometry across all SNe, all posterior samples, all bands and at all phases requested.

        """
        if type(chains) == str:
            with open(chains, 'rb') as file:
                chains = pickle.load(file)

        if num_sne is None:
            num_sne = chains['theta'].shape[2]
        if num_samples is None:
            num_samples = chains['theta'].shape[0] * chains['theta'].shape[1]

        if isinstance(zs, float):
            zs = np.array([zs])
        if isinstance(ebv_mws, float):
            ebv_mws = np.array([ebv_mws])

        if mean:
            num_samples = 1

        band_list = isinstance(bands[0], list)
        if band_list:
            max_bands = np.max([len(b) for b in bands])
        else:
            max_bands = len(bands)

        flux_grid = jnp.zeros((num_sne, num_samples, max_bands, len(t)))
        band_weights = self.band_weights

        print('Getting best fit light curves from chains...')
        for i in tqdm(np.arange(num_sne)):
            if band_list:
                fit_bands = bands[i]
            else:
                fit_bands = bands
            theta = chains['theta'][..., i].flatten(order='F')
            AV = chains['AV'][..., i].flatten(order='F')
            tmax = chains['tmax'][..., i].flatten(order='F')
            if 'RV' in chains.keys():
                RV = chains['RV'][..., i].flatten(order='F')
            elif 'RV_tform' in chains.keys():  # popRV guide emits the latent, map it back through the population prior
                rvt = chains['RV_tform'][..., i].flatten(order='F')
                phi = float(norm.cdf((self.trunc_val - self.mu_R) / self.sigma_R))
                RV = np.array(self.mu_R + self.sigma_R * ndtri(phi + rvt * (1 - phi)))
            else:
                RV = None
            mu = chains['mu'][..., i].flatten(order='F')
            eps = chains['eps'][..., i]
            eps = eps.reshape((eps.shape[0] * eps.shape[1], eps.shape[2]), order='F')
            eps = eps.reshape((eps.shape[0], self.l_knots.shape[0] - 2, self.tau_knots.shape[0]), order='F')
            eps_full = jnp.zeros((eps.shape[0], self.l_knots.shape[0], self.tau_knots.shape[0]))
            eps = eps_full.at[:, 1:-1, :].set(eps)
            del_M = chains['delM'][..., i].flatten(order='F')

            theta, AV, mu, eps, del_M, tmax = theta[:num_samples], AV[:num_samples], mu[:num_samples], \
                                        eps[:num_samples, ...], del_M[:num_samples, ...], tmax[:num_samples, ...]
            if RV is not None:
                RV = RV[:num_samples, ...]
            if mean:
                theta, AV, mu, eps, del_M, tmax = theta.mean()[None], AV.mean()[None], mu.mean()[None], eps.mean(axis=0)[None], del_M.mean()[None], tmax.mean()[None]
                if RV is not None:
                    RV = RV.mean()[None]

            if self.band_weights is not None:
                self.band_weights = band_weights[i:i + 1, ...]

            lc, lc_err, params = self.simulate_light_curve(t, theta.shape[0], fit_bands, theta=theta, AV=AV, mu=mu, tmax=tmax,
                                                           del_M=del_M, eps=eps, RV=RV, z=zs[i], write_to_files=False,
                                                           ebv_mw=ebv_mws[i], yerr=0, mag=mag)
            lc = lc.T
            lc = lc.reshape(num_samples, len(fit_bands), len(t))
            flux_grid = flux_grid.at[i, :, :len(fit_bands), :].set(lc)

        return flux_grid
