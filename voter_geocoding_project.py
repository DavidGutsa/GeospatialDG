"""
Voter Address Geocoding Project

This script processes voter registration data from Greene and Pitt counties,
geocodes addresses using local coordinate data, performs spatial joins with parcel data,
and generates visualizations and reports. Both counties process all available voters.

All spatial data uses EPSG:2264 (NAD83 / North Carolina State Plane coordinates in feet).

Author: [Your Name]
Date: [Current Date]
"""

import pandas as pd
import geopandas as gpd
import os
import warnings
import numpy as np
from shapely.geometry import Point, box
import fiona
import re
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

warnings.filterwarnings('ignore')

class VoterGeocodingProject:
    """
    Comprehensive voter geocoding project that handles data processing,
    geocoding, spatial analysis, and visualization.
    """
    
    def __init__(self):
        """Initialize the project with configuration."""
        self.counties = ['Greene', 'Pitt']
        self.total_voters = {'greene': 12822, 'pitt': 12822}  # Both counties: all voters
        self.output_files = []
        
    def read_voter_file(self, filename, limit=None):
        """
        Read voter file with proper encoding handling and limit records.
        
        Args:
            filename (str): Path to the voter registration file
            limit (int): Maximum number of records to read (None for all records)
            
        Returns:
            pandas.DataFrame: Voter registration data
        """
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        
        for encoding in encodings:
            try:
                df = pd.read_csv(filename, sep='\t', encoding=encoding, low_memory=False)
                # Limit records if specified
                if limit and len(df) > limit:
                    df = df.head(limit)
                return df
            except:
                continue
        
        return None
    
    def standardize_address(self, address):
        """
        Clean and standardize address for matching.
        
        Args:
            address (str): Raw address string
            
        Returns:
            str: Cleaned and standardized address
        """
        if pd.isna(address):
            return ""
        
        clean_addr = str(address).upper().strip()
        
        # Remove unit numbers and special markers
        clean_addr = re.sub(r'\s+#[A-Z0-9]+', '', clean_addr)
        clean_addr = re.sub(r'\s+REMOVED', '', clean_addr)
        
        # Standardize abbreviations
        abbreviation_mapping = {
            'HWY': 'HIGHWAY',
            'RD': 'ROAD',
            'DR': 'DRIVE',
            'ST': 'STREET',
            'AVE': 'AVENUE',
            'BLVD': 'BOULEVARD',
            'LN': 'LANE',
            'CT': 'COURT',
            'CIR': 'CIRCLE',
            'PL': 'PLACE',
            'WAY': 'WAY',
            'TER': 'TERRACE'
        }
        
        for old_abbr, new_abbr in abbreviation_mapping.items():
            clean_addr = re.sub(rf'\b{old_abbr}\b', new_abbr, clean_addr)
        
        return clean_addr.strip()
    
    def extract_street_number(self, address):
        """
        Extract street number from address string.
        
        Args:
            address (str): Address string
            
        Returns:
            int or None: Street number if found, None otherwise
        """
        if pd.isna(address):
            return None
        
        match = re.match(r'^(\d+)', str(address))
        if match:
            return int(match.group(1))
        return None
    
    def match_voters_to_addresses(self, voter_data, address_points, county_name):
        """
        Match voter addresses to address points using exact and partial matching.
        
        Args:
            voter_data (pandas.DataFrame): Voter registration data
            address_points (geopandas.GeoDataFrame): Address points with coordinates
            county_name (str): Name of the county being processed
            
        Returns:
            geopandas.GeoDataFrame: Geocoded voter data with coordinates
        """
        # Clean and standardize addresses
        voter_data['clean_address'] = voter_data['res_street_address'].apply(self.standardize_address)
        voter_data['street_number'] = voter_data['res_street_address'].apply(self.extract_street_number)
        
        address_points['clean_st_address'] = address_points['St_Address'].apply(self.standardize_address)
        address_points['street_number'] = address_points['St_Address'].apply(self.extract_street_number)
        
        # Create address lookup dictionary
        address_lookup = {row['clean_st_address']: row for idx, row in address_points.iterrows() 
                         if row['clean_st_address']}
        
        matched_voters = []
        
        for idx, voter in voter_data.iterrows():
            voter_addr = voter['clean_address']
            voter_zip = voter['zip_code']
            
            if not voter_addr or pd.isna(voter_zip):
                continue
            
            # Try exact match first
            if voter_addr in address_lookup:
                address_point = address_lookup[voter_addr]
                voter_point = voter.copy()
                voter_point['geometry'] = address_point.geometry
                voter_point['address_match_type'] = 'exact'
                voter_point['matched_address'] = address_point['St_Address']
                matched_voters.append(voter_point)
                continue
            
            # Try partial match by street number and street name
            voter_street_num = voter['street_number']
            if voter_street_num:
                for addr_key, addr_data in address_lookup.items():
                    addr_street_num = addr_data['street_number']
                    
                    if (addr_street_num == voter_street_num and 
                        any(word in addr_key for word in voter_addr.split() if len(word) > 3)):
                        
                        voter_point = voter.copy()
                        voter_point['geometry'] = addr_data.geometry
                        voter_point['address_match_type'] = 'partial'
                        voter_point['matched_address'] = addr_data['St_Address']
                        matched_voters.append(voter_point)
                        break
        
        if matched_voters:
            gdf = gpd.GeoDataFrame(matched_voters, crs="EPSG:4326")
            # Convert to North Carolina State Plane coordinates
            return gdf.to_crs("EPSG:2264")
        else:
            return None
    
    def load_address_points(self, county_name):
        """
        Load address points from GDB file.
        
        Args:
            county_name (str): Name of the county (e.g., 'GREENE', 'PITT')
            
        Returns:
            geopandas.GeoDataFrame: Address points with coordinates
        """
        gdb_path = f'{county_name.upper()}.gdb'
        if not os.path.exists(gdb_path):
            return None
        
        layers = fiona.listlayers(gdb_path)
        if layers:
            address_gdf = gpd.read_file(gdb_path, layer=layers[0])
            
            # Convert to North Carolina State Plane coordinates
            if address_gdf.crs != "EPSG:2264":
                address_gdf = address_gdf.to_crs("EPSG:2264")
            
            return address_gdf
        
        return None
    
    def process_county(self, county_name):
        """
        Process a single county's voter and parcel data.
        
        Args:
            county_name (str): Name of the county to process
            
        Returns:
            str: Path to the output GeoPackage file or None if failed
        """
        output_file = f'{county_name.lower()}_geocoded_voters.gpkg'
        
        # Force regeneration - remove existing file if it exists
        if os.path.exists(output_file):
            try:
                os.remove(output_file)
                print(f"Removed existing file: {output_file}")
            except:
                pass
        
        voter_file = f'ncvoter{county_name}.txt'
        if not os.path.exists(voter_file):
            print(f"Voter file not found: {voter_file}")
            return None
        
        # Process all voters for both counties
        limit = None  # Process all voters
        print(f"Processing {county_name} County with ALL voters...")
        
        voters_df = self.read_voter_file(voter_file, limit=limit)
        if voters_df is None:
            print(f"Failed to read voter file: {voter_file}")
            return None
        
        print(f"Loaded {len(voters_df)} voter records for {county_name}")
        
        address_gdf = self.load_address_points(county_name)
        if address_gdf is None:
            print(f"Failed to load address points for {county_name}")
            return None
        
        print(f"Loaded {len(address_gdf)} address points for {county_name}")
        
        geocoded_voters = self.match_voters_to_addresses(voters_df, address_gdf, county_name)
        if geocoded_voters is None or len(geocoded_voters) == 0:
            print(f"No voters geocoded for {county_name}")
            return None
        
        print(f"Geocoded {len(geocoded_voters)} voters for {county_name}")
        
        parcel_file = f'nc_{county_name.lower()}_parcels_poly.shp'
        if not os.path.exists(parcel_file):
            print(f"Parcel file not found: {parcel_file}")
            return None
        
        parcels_gdf = gpd.read_file(parcel_file)
        
        # Convert to North Carolina State Plane coordinates
        if parcels_gdf.crs != "EPSG:2264":
            parcels_gdf = parcels_gdf.to_crs("EPSG:2264")
        
        joined_gdf = gpd.sjoin(
            geocoded_voters, 
            parcels_gdf, 
            how='left', 
            predicate='within'
        )
        
        joined_gdf.to_file(output_file, driver='GPKG')
        print(f"Created: {output_file}")
        
        return output_file
    
    def generate_report(self):
        """
        Generate a comprehensive report of geocoding results.
        """
        print("=" * 80)
        print("VOTER GEOCODING SUCCESS REPORT")
        print("=" * 80)
        
        results = {}
        
        for county in self.counties:
            gpkg_file = f'{county.lower()}_geocoded_voters.gpkg'
            
            if os.path.exists(gpkg_file):
                gdf = gpd.read_file(gpkg_file)
                
                geocoded_count = len(gdf)
                total_count = self.total_voters[county.lower()]
                success_rate = (geocoded_count / total_count) * 100
                
                if 'address_match_type' in gdf.columns:
                    match_types = gdf['address_match_type'].value_counts()
                    exact_matches = match_types.get('exact', 0)
                    partial_matches = match_types.get('partial', 0)
                else:
                    exact_matches = 0
                    partial_matches = geocoded_count
                
                results[county.lower()] = {
                    'total_voters': total_count,
                    'geocoded_voters': geocoded_count,
                    'success_rate': success_rate,
                    'exact_matches': exact_matches,
                    'partial_matches': partial_matches,
                    'data': gdf
                }
                
                print(f"\n{county.upper()} COUNTY:")
                print(f"  Total voters in file: {total_count:,}")
                print(f"  Successfully geocoded: {geocoded_count:,}")
                print(f"  Success rate: {success_rate:.1f}%")
                print(f"  Exact matches: {exact_matches:,} ({exact_matches/geocoded_count*100:.1f}%)")
                print(f"  Partial matches: {partial_matches:,} ({partial_matches/geocoded_count*100:.1f}%)")
        
        return results
    
    def create_visualizations(self, results):
        """
        Create all visualizations for the results.
        """
        if not results:
            print("No results to visualize.")
            return
        
        print("\nCreating visualizations...")
        
        # Success rate chart
        self.create_success_rate_chart(results)
        
        # Match type chart
        self.create_match_type_chart(results)
        
        # Voter density maps
        self.create_voter_density_map(results)
    
    def create_success_rate_chart(self, results):
        """Create a bar chart showing geocoding success rates."""
        counties = list(results.keys())
        success_rates = [results[county]['success_rate'] for county in counties]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(counties, success_rates, color=['#2E86AB', '#A23B72'])
        
        for bar, rate in zip(bars, success_rates):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.title('Voter Address Geocoding Success Rate by County', fontsize=16, fontweight='bold')
        plt.ylabel('Success Rate (%)', fontsize=12)
        plt.xlabel('County', fontsize=12)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('geocoding_success_rate.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_match_type_chart(self, results):
        """Create a stacked bar chart showing exact vs partial matches."""
        counties = list(results.keys())
        exact_matches = [results[county]['exact_matches'] for county in counties]
        partial_matches = [results[county]['partial_matches'] for county in counties]
        
        plt.figure(figsize=(10, 6))
        
        x = np.arange(len(counties))
        width = 0.35
        
        plt.bar(x, exact_matches, width, label='Exact Matches', color='#2E86AB')
        plt.bar(x, partial_matches, width, bottom=exact_matches, label='Partial Matches', color='#A23B72')
        
        plt.xlabel('County', fontsize=12)
        plt.ylabel('Number of Voters', fontsize=12)
        plt.title('Address Matching Results by County', fontsize=16, fontweight='bold')
        plt.xticks(x, counties)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        for i, county in enumerate(counties):
            total = exact_matches[i] + partial_matches[i]
            plt.text(i, total + 10, f'{total:,}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('match_type_breakdown.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_voter_density_map(self, results):
        """Create a map showing voter density by county."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        for i, (county, data) in enumerate(results.items()):
            ax = ax1 if i == 0 else ax2
            
            gdf = data['data']
            
            # Create a simple scatter plot without legend
            gdf.plot(ax=ax, markersize=2, alpha=0.7, color='blue')
            
            ax.set_title(f'{county.upper()} County - Geocoded Voters', fontsize=14, fontweight='bold')
            ax.set_xlabel('Easting (ft)')
            ax.set_ylabel('Northing (ft)')
            ax.grid(True, alpha=0.3)
            
            stats_text = f"Geocoded: {data['geocoded_voters']:,}\nSuccess Rate: {data['success_rate']:.1f}%"
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('voter_density_maps.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_political_affiliation_property_values(self, results):
        """
        Analyze the relationship between political affiliation and property values.
        
        Args:
            results (dict): Results from geocoding process
        """
        print("\n" + "=" * 80)
        print("POLITICAL AFFILIATION vs PROPERTY VALUE ANALYSIS")
        print("=" * 80)
        
        for county in self.counties:
            gpkg_file = f'{county.lower()}_geocoded_voters.gpkg'
            
            if not os.path.exists(gpkg_file):
                continue
                
            gdf = gpd.read_file(gpkg_file)
            
            # Check if we have the necessary fields
            if 'PARVAL' not in gdf.columns:
                print(f"\n{county.upper()} COUNTY: PARVAL field not found in parcel data")
                continue
                
            if 'party_cd' not in gdf.columns:
                print(f"\n{county.upper()} COUNTY: party_cd field not found in voter data")
                continue
            
            print(f"\n{county.upper()} COUNTY ANALYSIS:")
            print("-" * 50)
            
            # Clean and filter data
            analysis_data = gdf[['party_cd', 'PARVAL']].copy()
            analysis_data = analysis_data.dropna()
            
            # Remove invalid property values (negative or zero)
            analysis_data = analysis_data[analysis_data['PARVAL'] > 0]
            
            if len(analysis_data) == 0:
                print("No valid property value data found")
                continue
            
            # Get unique parties and their statistics
            party_stats = analysis_data.groupby('party_cd').agg({
                'PARVAL': ['count', 'mean', 'median', 'std', 'min', 'max']
            }).round(2)
            
            # Flatten column names
            party_stats.columns = ['count', 'mean', 'median', 'std', 'min', 'max']
            party_stats = party_stats.sort_values('count', ascending=False)
            
            print(f"Total voters with property data: {len(analysis_data)}")
            print(f"Political parties found: {len(party_stats)}")
            print()
            
            # Display party statistics
            print("Property Value Statistics by Political Party:")
            print(f"{'Party':<15} {'Count':<8} {'Mean':<12} {'Median':<12} {'Std Dev':<12} {'Min':<12} {'Max':<12}")
            print("-" * 90)
            
            for party, stats in party_stats.iterrows():
                print(f"{party:<15} {stats['count']:<8} ${stats['mean']:<11,.0f} ${stats['median']:<11,.0f} "
                      f"${stats['std']:<11,.0f} ${stats['min']:<11,.0f} ${stats['max']:<11,.0f}")
            
            # Calculate overall statistics
            overall_mean = analysis_data['PARVAL'].mean()
            overall_median = analysis_data['PARVAL'].median()
            
            print("-" * 90)
            print(f"{'OVERALL':<15} {len(analysis_data):<8} ${overall_mean:<11,.0f} ${overall_median:<11,.0f}")
            
            # Find the party with highest and lowest mean property values
            if len(party_stats) > 1:
                highest_party = party_stats.loc[party_stats['mean'].idxmax()]
                lowest_party = party_stats.loc[party_stats['mean'].idxmin()]
                
                print(f"\nKey Findings:")
                print(f"  • Highest mean property value: {party_stats['mean'].idxmax()} (${highest_party['mean']:,.0f})")
                print(f"  • Lowest mean property value: {party_stats['mean'].idxmin()} (${lowest_party['mean']:,.0f})")
                print(f"  • Difference: ${highest_party['mean'] - lowest_party['mean']:,.0f}")
                
                # Calculate percentage difference
                pct_diff = ((highest_party['mean'] - lowest_party['mean']) / lowest_party['mean']) * 100
                print(f"  • Percentage difference: {pct_diff:.1f}%")
            
            # Property value distribution analysis
            print(f"\nProperty Value Distribution:")
            value_ranges = [
                (0, 20000, "Under $20k"),
                (20000, 40000, "$20k-$40k"),
                (40000, 60000, "$40k-$60k"),
                (60000, 80000, "$60k-$80k"),
                (80000, 100000, "$80k-$100k"),
                (100000, 120000, "$100k-$120k"),
                (120000, 140000, "$120k-$140k"),
                (140000, 160000, "$140k-$160k"),
                (160000, 180000, "$160k-$180k"),
                (180000, 200000, "$180k-$200k"),
                (200000, 1000000, "$200k-$1mil"),
                (1000000, float('inf'), "$1mil+")
            ]
            
            for min_val, max_val, label in value_ranges:
                if max_val == float('inf'):
                    count = len(analysis_data[analysis_data['PARVAL'] >= min_val])
                else:
                    count = len(analysis_data[(analysis_data['PARVAL'] >= min_val) & (analysis_data['PARVAL'] < max_val)])
                
                pct = (count / len(analysis_data)) * 100
                print(f"  • {label}: {count} voters ({pct:.1f}%)")
    
    def compare_counties_political_analysis(self, results):
        """
        Compare political affiliation and property value findings between counties.
        
        Args:
            results (dict): Results from geocoding process
        """
        print("\n" + "=" * 80)
        print("COUNTY COMPARISON: POLITICAL AFFILIATION vs PROPERTY VALUES")
        print("=" * 80)
        
        county_data = {}
        
        for county in self.counties:
            gpkg_file = f'{county.lower()}_geocoded_voters.gpkg'
            
            if not os.path.exists(gpkg_file):
                continue
                
            gdf = gpd.read_file(gpkg_file)
            
            if 'PARVAL' not in gdf.columns or 'party_cd' not in gdf.columns:
                continue
            
            # Clean data
            analysis_data = gdf[['party_cd', 'PARVAL']].copy()
            analysis_data = analysis_data.dropna()
            analysis_data = analysis_data[analysis_data['PARVAL'] > 0]
            
            if len(analysis_data) > 0:
                county_data[county] = analysis_data
        
        if len(county_data) < 2:
            print("Need data from at least 2 counties for comparison")
            return
        
        print(f"\nComparing {len(county_data)} counties:")
        
        # Compare overall statistics
        print(f"\nOverall Property Value Comparison:")
        print(f"{'County':<12} {'Voters':<8} {'Mean Value':<15} {'Median Value':<15} {'Std Dev':<12}")
        print("-" * 70)
        
        for county, data in county_data.items():
            mean_val = data['PARVAL'].mean()
            median_val = data['PARVAL'].median()
            std_val = data['PARVAL'].std()
            print(f"{county:<12} {len(data):<8} ${mean_val:<14,.0f} ${median_val:<14,.0f} ${std_val:<11,.0f}")
        
        # Compare party distributions
        print(f"\nPolitical Party Distribution:")
        all_parties = set()
        for data in county_data.values():
            all_parties.update(data['party_cd'].unique())
        
        print(f"{'Party':<15}", end="")
        for county in county_data.keys():
            print(f"{county:<12}", end="")
        print()
        print("-" * (15 + 12 * len(county_data)))
        
        for party in sorted(all_parties):
            print(f"{party:<15}", end="")
            for county, data in county_data.items():
                count = len(data[data['party_cd'] == party])
                pct = (count / len(data)) * 100 if len(data) > 0 else 0
                print(f"{count} ({pct:.1f}%)".ljust(12), end="")
            print()
        
        # Compare property value ranges
        print(f"\nProperty Value Range Comparison:")
        value_ranges = [
            (0, 20000, "Under $20k"),
            (20000, 40000, "$20k-$40k"),
            (40000, 60000, "$40k-$60k"),
            (60000, 80000, "$60k-$80k"),
            (80000, 100000, "$80k-$100k"),
            (100000, 120000, "$100k-$120k"),
            (120000, 140000, "$120k-$140k"),
            (140000, 160000, "$140k-$160k"),
            (160000, 180000, "$160k-$180k"),
            (180000, 200000, "$180k-$200k"),
            (200000, 1000000, "$200k-$1mil"),
            (1000000, float('inf'), "$1mil+")
        ]
        
        for min_val, max_val, label in value_ranges:
            print(f"\n{label}:")
            print(f"{'County':<12} {'Count':<8} {'Percentage':<12}")
            print("-" * 35)
            
            for county, data in county_data.items():
                if max_val == float('inf'):
                    count = len(data[data['PARVAL'] >= min_val])
                else:
                    count = len(data[(data['PARVAL'] >= min_val) & (data['PARVAL'] < max_val)])
                
                pct = (count / len(data)) * 100
                print(f"{county:<12} {count:<8} {pct:.1f}%")
        
        # Key insights
        print(f"\nKey Insights:")
        
        # Find county with highest/lowest mean property values
        county_means = {county: data['PARVAL'].mean() for county, data in county_data.items()}
        highest_county = max(county_means, key=county_means.get)
        lowest_county = min(county_means, key=county_means.get)
        
        print(f"  • {highest_county} County has highest mean property value: ${county_means[highest_county]:,.0f}")
        print(f"  • {lowest_county} County has lowest mean property value: ${county_means[lowest_county]:,.0f}")
        
        if len(county_means) > 1:
            diff = county_means[highest_county] - county_means[lowest_county]
            pct_diff = (diff / county_means[lowest_county]) * 100
            print(f"  • Difference: ${diff:,.0f} ({pct_diff:.1f}%)")
        
        # Compare voter counts
        county_counts = {county: len(data) for county, data in county_data.items()}
        print(f"  • Voter data available: {sum(county_counts.values())} total voters")
        for county, count in county_counts.items():
            print(f"    - {county}: {count} voters")
    
    def perform_spatial_analyses(self, results):
        """
        Perform five additional spatial analyses on voter characteristics.
        
        Args:
            results (dict): Results from geocoding process
        """
        print("\n" + "=" * 80)
        print("ADDITIONAL SPATIAL ANALYSES")
        print("=" * 80)
        
        for county in self.counties:
            gpkg_file = f'{county.lower()}_geocoded_voters.gpkg'
            
            if not os.path.exists(gpkg_file):
                continue
                
            gdf = gpd.read_file(gpkg_file)
            
            print(f"\n{county.upper()} COUNTY SPATIAL ANALYSES:")
            print("-" * 50)
            
            # Analysis 1: Urban vs Rural Analysis
            self.urban_rural_analysis(gdf, county)
            
            # Analysis 2: Distance to County Centers
            self.distance_to_centers_analysis(gdf, county)
            
            # Analysis 3: Property Value Clustering
            self.property_value_clustering_analysis(gdf, county)
            
            # Analysis 4: Political Party Clustering
            self.political_party_clustering_analysis(gdf, county)
            
            # Analysis 5: Voter Density Analysis
            self.voter_density_analysis(gdf, county)
    
    def urban_rural_analysis(self, gdf, county):
        """
        Analysis 1: Urban vs Rural Analysis based on distance from center and property values.
        """
        print(f"\n1. URBAN vs RURAL ANALYSIS:")
        
        # Calculate distance from county center
        centroid = gdf.unary_union.centroid
        gdf['distance_from_center'] = gdf.geometry.distance(centroid)
        
        # Classify areas based on distance and property values
        median_distance = gdf['distance_from_center'].median()
        median_property_value = gdf['PARVAL'].median()
        
        gdf['area_type'] = 'Rural'
        gdf.loc[(gdf['distance_from_center'] <= median_distance) & (gdf['PARVAL'] >= median_property_value), 'area_type'] = 'Urban'
        gdf.loc[(gdf['distance_from_center'] <= median_distance) & (gdf['PARVAL'] < median_property_value), 'area_type'] = 'Suburban'
        
        # Report results
        for area_type in ['Urban', 'Suburban', 'Rural']:
            area_data = gdf[gdf['area_type'] == area_type]
            count = len(area_data)
            if count > 0:
                mean_val = area_data['PARVAL'].mean()
                print(f"  • {area_type}: {count} voters, avg property value: ${mean_val:,.0f}")
        
        # Save results
        output_file = f'{county.lower()}_urban_rural_analysis.gpkg'
        gdf.to_file(output_file, driver='GPKG')
        print(f"  • Saved: {output_file}")
    
    def distance_to_centers_analysis(self, gdf, county):
        """
        Analysis 2: Distance to County Centers Analysis.
        """
        print(f"\n2. DISTANCE TO CENTERS ANALYSIS:")
        
        # Calculate distance to county center
        county_centroid = gdf.unary_union.centroid
        gdf['distance_to_center'] = gdf.geometry.distance(county_centroid)
        
        # Analyze by distance zones (in feet)
        zones = [
            (0, 5000, "Very Close (0-5k ft)"),
            (5000, 10000, "Close (5-10k ft)"),
            (10000, 20000, "Moderate (10-20k ft)"),
            (20000, float('inf'), "Far (>20k ft)")
        ]
        
        print(f"  • Distance zones:")
        for min_dist, max_dist, label in zones:
            if max_dist == float('inf'):
                zone_data = gdf[gdf['distance_to_center'] >= min_dist]
            else:
                zone_data = gdf[(gdf['distance_to_center'] >= min_dist) & (gdf['distance_to_center'] < max_dist)]
            
            if len(zone_data) > 0:
                mean_val = zone_data['PARVAL'].mean()
                print(f"    {label}: {len(zone_data)} voters, avg property value: ${mean_val:,.0f}")
        
        # Save results
        output_file = f'{county.lower()}_distance_analysis.gpkg'
        gdf.to_file(output_file, driver='GPKG')
        print(f"  • Saved: {output_file}")
    
    def property_value_clustering_analysis(self, gdf, county):
        """
        Analysis 3: Property Value Clustering Analysis.
        """
        print(f"\n3. PROPERTY VALUE CLUSTERING ANALYSIS:")
        
        # Create property value categories
        gdf['property_category'] = 'Low'
        gdf.loc[gdf['PARVAL'] >= gdf['PARVAL'].quantile(0.75), 'property_category'] = 'High'
        gdf.loc[(gdf['PARVAL'] >= gdf['PARVAL'].quantile(0.25)) & 
                (gdf['PARVAL'] < gdf['PARVAL'].quantile(0.75)), 'property_category'] = 'Medium'
        
        # Calculate nearest neighbor distances
        coords = np.array([[point.x, point.y] for point in gdf.geometry])
        distances = squareform(pdist(coords))
        gdf['nearest_neighbor_distance'] = [np.min(distances[i][distances[i] > 0]) for i in range(len(distances))]
        
        # Analyze clustering by property category
        print(f"  • Property value clustering:")
        for category in ['Low', 'Medium', 'High']:
            category_data = gdf[gdf['property_category'] == category]
            if len(category_data) > 0:
                mean_distance = category_data['nearest_neighbor_distance'].mean()
                mean_val = category_data['PARVAL'].mean()
                print(f"    {category}: {len(category_data)} voters, avg value: ${mean_val:,.0f}")
        
        # Save results
        output_file = f'{county.lower()}_property_clustering.gpkg'
        gdf.to_file(output_file, driver='GPKG')
        print(f"  • Saved: {output_file}")
    
    def political_party_clustering_analysis(self, gdf, county):
        """
        Analysis 4: Political Party Clustering Analysis.
        """
        print(f"\n4. POLITICAL PARTY CLUSTERING ANALYSIS:")
        
        # Analyze spatial distribution of political parties
        for party in gdf['party_cd'].unique():
            party_data = gdf[gdf['party_cd'] == party]
            if len(party_data) > 1:
                # Calculate centroid and spread for each party
                party_centroid = party_data.unary_union.centroid
                distances = party_data.geometry.distance(party_centroid)
                avg_distance = distances.mean()
                
                print(f"  • {party} party: {len(party_data)} voters, avg distance from centroid: {avg_distance:.6f}")
        
        # Calculate political diversity in local areas
        gdf['political_diversity_zone'] = 'Low'
        for idx, voter in gdf.iterrows():
            buffer_zone = voter.geometry.buffer(5000)  # 5000 ft buffer (approximately 1 mile)
            nearby_voters = gdf[gdf.geometry.within(buffer_zone)]
            
            if len(nearby_voters) > 1:
                unique_parties = nearby_voters['party_cd'].nunique()
                if unique_parties >= 3:
                    gdf.loc[idx, 'political_diversity_zone'] = 'High'
                elif unique_parties == 2:
                    gdf.loc[idx, 'political_diversity_zone'] = 'Medium'
        
        # Report diversity zones
        diversity_stats = gdf['political_diversity_zone'].value_counts()
        print(f"  • Political diversity zones:")
        for zone, count in diversity_stats.items():
            print(f"    {zone} diversity: {count} voters")
        
        # Save results
        output_file = f'{county.lower()}_political_clustering.gpkg'
        gdf.to_file(output_file, driver='GPKG')
        print(f"  • Saved: {output_file}")
    
    def voter_density_analysis(self, gdf, county):
        """
        Analysis 5: Voter Density Analysis.
        """
        print(f"\n5. VOTER DENSITY ANALYSIS:")
        
        # Create a grid for density analysis
        bounds = gdf.total_bounds
        grid_size = 5000  # 5000 ft grid (approximately 1 mile)
        
        # Count voters in grid cells
        density_data = []
        for x in np.arange(bounds[0], bounds[2], grid_size):
            for y in np.arange(bounds[1], bounds[3], grid_size):
                cell_bounds = [x, y, x + grid_size, y + grid_size]
                cell_polygon = gpd.GeoDataFrame(geometry=[box(*cell_bounds)], crs=gdf.crs)
                
                voters_in_cell = gdf[gdf.geometry.intersects(cell_polygon.geometry.iloc[0])]
                voter_count = len(voters_in_cell)
                
                if voter_count > 0:
                    avg_property_value = voters_in_cell['PARVAL'].mean()
                    party_dist = voters_in_cell['party_cd'].value_counts()
                    dominant_party = party_dist.index[0] if len(party_dist) > 0 else 'None'
                    
                    density_data.append({
                        'geometry': cell_polygon.geometry.iloc[0],
                        'voter_count': voter_count,
                        'avg_property_value': avg_property_value,
                        'dominant_party': dominant_party,
                        'density_category': 'High' if voter_count >= 5 else 'Medium' if voter_count >= 2 else 'Low'
                    })
        
        # Create density GeoDataFrame
        density_gdf = gpd.GeoDataFrame(density_data, crs=gdf.crs)
        
        # Report density patterns
        print(f"  • Voter density analysis:")
        for density in ['Low', 'Medium', 'High']:
            density_data = density_gdf[density_gdf['density_category'] == density]
            if len(density_data) > 0:
                avg_property_value = density_data['avg_property_value'].mean()
                print(f"    {density} density: {len(density_data)} cells, avg property value: ${avg_property_value:,.0f}")
        
        # Save results
        output_file = f'{county.lower()}_voter_density.gpkg'
        density_gdf.to_file(output_file, driver='GPKG')
        print(f"  • Saved: {output_file}")
        
        # Add density information to original data
        gdf['density_zone'] = 'Low'
        for idx, voter in gdf.iterrows():
            for _, cell in density_gdf.iterrows():
                if voter.geometry.intersects(cell.geometry):
                    gdf.loc[idx, 'density_zone'] = cell['density_category']
                    break
        
        output_file_voters = f'{county.lower()}_voters_with_density.gpkg'
        gdf.to_file(output_file_voters, driver='GPKG')
        print(f"  • Saved: {output_file_voters}")
    
    def run(self):
        """
        Run the complete geocoding project.
        """
        print("Starting Voter Geocoding Project...")
        print(f"Processing counties: {self.counties}")
        
        # Process each county
        for county in self.counties:
            print(f"\nProcessing {county} County...")
            output_file = self.process_county(county)
            if output_file:
                self.output_files.append(output_file)
                print(f"✓ {county} County processed successfully")
            else:
                print(f"✗ {county} County processing failed")
        
        print(f"\nGenerating report...")
        # Generate report
        results = self.generate_report()
        
        print(f"Creating visualizations...")
        # Create visualizations
        self.create_visualizations(results)
        
        print(f"Analyzing political affiliation vs property values...")
        # Analyze political affiliation vs property values
        self.analyze_political_affiliation_property_values(results)

        print(f"Comparing counties for political analysis...")
        # Compare counties for political analysis
        self.compare_counties_political_analysis(results)
        
        print(f"Performing additional spatial analyses...")
        # Perform additional spatial analyses
        self.perform_spatial_analyses(results)
        
        # Overall summary
        if results:
            print("\n" + "=" * 80)
            print("OVERALL SUMMARY")
            print("=" * 80)
            
            total_geocoded = sum(results[county]['geocoded_voters'] for county in results)
            total_voters = sum(results[county]['total_voters'] for county in results)
            overall_success_rate = (total_geocoded / total_voters) * 100
            
            print(f"Total voters processed: {total_voters:,}")
            print(f"Total successfully geocoded: {total_geocoded:,}")
            print(f"Overall success rate: {overall_success_rate:.1f}%")
            
            print(f"\nFiles created:")
            print(f"  - geocoding_success_rate.png")
            print(f"  - match_type_breakdown.png") 
            print(f"  - voter_density_maps.png")
            
            print(f"\nGeoPackage files:")
            for county in self.counties:
                gpkg_file = f'{county.lower()}_geocoded_voters.gpkg'
                if os.path.exists(gpkg_file):
                    file_size = os.path.getsize(gpkg_file) / (1024 * 1024)
                    print(f"  - {gpkg_file} ({file_size:.2f} MB)")
        
        print(f"\nProject completed successfully!")

def main():
    """Main function to run the voter geocoding project."""
    print("=" * 80)
    print("STARTING VOTER GEOCODING PROJECT")
    print("=" * 80)
    
    try:
        project = VoterGeocodingProject()
        print("Project initialized successfully")
        project.run()
        print("Project completed successfully!")
    except Exception as e:
        print(f"Error running project: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 