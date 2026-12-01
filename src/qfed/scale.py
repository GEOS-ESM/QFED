#!/usr/bin/env python3
"""
QFED Scaling Module

Applies monthly, regional, and biome-specific scaling factors to QFED aerosol emissions 
using a precomputed climatology NetCDF file. Modifies output files in place.
"""

import os
import logging
import netCDF4 as nc
import numpy as np
import xarray as xr
import shutil
from datetime import datetime, timedelta
from qfed import cli_utils

# Bounding boxes for regional scaling: [lat_min, lat_max, lon_min, lon_max]
REGIONS = {
    'NA_Boreal': [50, 80, -170, -50],
    'Eurasia_Boreal': [50, 80, 10, 180],
    'Central_South_America': [-60, 20, -90, -30],
    'Northern_Africa': [0, 30, -20, 50],
    'Southern_Africa': [-35, 0, 10, 50],
    'SE_Asia_Australia': [-45, 30, 90, 180],
    'Rest_of_World': [-90, 90, -180, 180] 
}

def apply_scaling_to_file(input_file, ds_sf, timestamp, species_name, save_original=False):
    """
    Apply monthly/regional/biome scaling to a single QFED file in place.
    
    Parameters:
    -----------
    input_file : str
        Path to input QFED file
    ds_sf : xarray.Dataset
        Loaded dataset containing the climatology scaling masks
    timestamp : datetime
        Timestamp of the current data being processed (used to extract month)
    species_name : str
        Species name for logging
    save_original : bool, default=False
        Whether to save a copy of the original file before scaling
    """
    
    # Check if scaling has already been applied
    with nc.Dataset(input_file, 'r') as check_file:
        if hasattr(check_file, 'regional_scaling_applied'):
            scaling_status = getattr(check_file, 'regional_scaling_applied')
            if scaling_status == 'True' or scaling_status is True:
                logging.warning(f"Regional scaling already applied to {species_name} file: {os.path.basename(input_file)}")
                return    
    
    # Save original data before applying the scaling (only if flag is True)
    if save_original:
        originaldata_file = input_file + '.original'
        if not os.path.exists(originaldata_file):
            shutil.copy2(input_file, originaldata_file)
            logging.debug(f"Created copy of original data: {originaldata_file}")
    
    # Open the file and apply scaling in place
    with nc.Dataset(input_file, 'r+') as ncfile:
        # Find all biome variables dynamically (e.g., 'biomass_tf', 'biomass_sv', etc.)
        biome_vars = [var for var in ncfile.variables if var.startswith('biomass_')]
        has_biomass_vars = len(biome_vars) > 0 or 'biomass' in ncfile.variables
        
        if not has_biomass_vars:
            logging.debug(f"No biomass variables found in {species_name} file, skipping scaling")
            return
        
        # Get grid dimensions and create masks
        lat = ncfile.variables['lat'][:]
        lon = ncfile.variables['lon'][:]
        lat2d, lon2d = np.meshgrid(lat, lon, indexing='ij')
        
        masks = {}
        processed_mask = np.zeros_like(lat2d, dtype=bool)
        
        for r_name, bounds in REGIONS.items():
            if r_name == 'Rest_of_World':
                masks[r_name] = ~processed_mask
            else:
                lat_min, lat_max, lon_min, lon_max = bounds
                m = (lat2d >= lat_min) & (lat2d <= lat_max) & (lon2d >= lon_min) & (lon2d <= lon_max)
                masks[r_name] = m
                processed_mask |= m

        month = timestamp.month
        scaled_total = None
        scaling_applied = False
        
        # Apply scaling to each discovered biome
        for var_name in biome_vars:
            b = var_name.split('_')[1] # e.g., 'tf' from 'biomass_tf'
            climo_var = f"{b}_scale_factor"
            
            original_data = ncfile.variables[var_name][:]
            scaling_map = np.ones_like(lat2d, dtype=np.float32)
            has_scaling = False
            
            # Check if this biome exists in the climatology dataset
            if climo_var in ds_sf.variables:
                has_scaling = True
                for r_name in REGIONS.keys():
                    try:
                        # Extract the scaling factor for this specific month and region
                        val = float(ds_sf[climo_var].sel(month=month, region=r_name).values)
                        scaling_map[masks[r_name]] = val
                    except Exception:
                        pass # Exception covers missing region/month, fallback leaves multiplier as 1.0
            
            if has_scaling:
                # Apply scaling based on data dimensions
                if original_data.ndim == 3:  # time, lat, lon
                    for t in range(original_data.shape[0]):
                        scaled_data = original_data[t] * scaling_map
                        ncfile.variables[var_name][t] = scaled_data
                        
                        if scaled_total is None:
                            scaled_total = np.zeros_like(original_data)
                        scaled_total[t] += scaled_data
                elif original_data.ndim == 2:  # lat, lon
                    scaled_data = original_data * scaling_map
                    ncfile.variables[var_name][:] = scaled_data
                    
                    if scaled_total is None:
                        scaled_total = np.zeros_like(original_data)
                    scaled_total += scaled_data
                
                scaling_applied = True
                logging.debug(f"Applied dynamic scaling to {var_name} in {species_name}")
            else:
                # No scaling mask available for this specific biome, add unscaled data to total
                if scaled_total is None:
                    scaled_total = np.zeros_like(original_data)
                scaled_total += original_data
                logging.debug(f"No scaling factor for {var_name}, using original data")
        
        # Update the total biomass variable if scaling was applied to any component
        if scaling_applied and scaled_total is not None and 'biomass' in ncfile.variables:
            ncfile.variables['biomass'][:] = scaled_total
            logging.debug(f"Updated total biomass for {species_name}")
        
        # Update global attributes to indicate processing status
        if scaling_applied:
            ncfile.setncattr('regional_scaling_applied', 'True')
            ncfile.setncattr('scaling_application_date', datetime.now().isoformat())
            ncfile.setncattr('scaling_method', 'Monthly regional biome scaling factors from climatology')
            
        logging.info(f"Scaling {'applied' if scaling_applied else 'skipped'} for {species_name}: {os.path.basename(input_file)}")


def apply_regional_scaling(emissions_file_template, timestamp, species_list, scaling_mask_file, 
                         scaled_output_dir=None, version='v3_2_0', ndays=1, save_original=False):
    """
    Apply regional scaling to QFED emission files.
    
    Parameters:
    -----------
    emissions_file_template : str
        Template for emissions file path (from config)
    timestamp : datetime
        Date for processing
    species_list : list
        List of all species
    scaling_mask_file : str
        Path to scaling mask NetCDF file
    scaled_output_dir : str, optional
        Output directory for scaled files (unused, files are modified in place)
    version : str
        QFED version string
    ndays : int, default=1
        Number of days to process
    save_original : bool, default=False
        Whether to save a copy of the original file before scaling
    """
    
    logging.info(f"Applying monthly regional biome scaling for {ndays} day(s) starting {timestamp.strftime('%Y-%m-%d')}")
    
    if not os.path.exists(scaling_mask_file):
        logging.error(f"Scaling mask file not found: {scaling_mask_file}")
        return
        
    try:
        # Load the climatology mask into memory once via xarray
        ds_sf = xr.open_dataset(scaling_mask_file)
    except Exception as e:
        logging.error(f"Failed to load climatology scaling masks: {e}")
        return
    
    # Loop through each day
    for n in range(ndays):
        current_date = timestamp + timedelta(days=n)
        logging.info(f"Processing scaling for day {n+1}/{ndays}: {current_date.strftime('%Y-%m-%d')}")
        
        # Process each species
        for species in species_list:
            
            # Construct input file path
            input_file = cli_utils.get_path(
                emissions_file_template,
                timestamp=current_date,
                species=species,
                version=version
            )
            
            if not os.path.exists(input_file):
                logging.warning(f"Input file not found: {input_file}")
                continue
            
            # Apply scaling in-place
            try:
                apply_scaling_to_file(input_file, ds_sf, current_date, species, save_original=save_original)
            except Exception as e:
                logging.error(f"Failed to apply scaling to {species} on {current_date.strftime('%Y-%m-%d')}: {e}")
                continue
            logging.info(f"Regional scaling completed for {current_date.strftime('%Y-%m-%d')}") 
            
    ds_sf.close()
    logging.info(f"Regional scaling completed for {ndays} day(s)")
