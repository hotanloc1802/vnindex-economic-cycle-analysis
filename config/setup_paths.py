"""
Helper script to configure data file paths.

Run this script to interactively set up your data file paths.
"""

from pathlib import Path
import json
import os


def setup_data_paths():
    """
    Interactive setup for data file paths.
    
    This will help you configure the DATA_PATHS in settings.py
    """
    print("=" * 60)
    print("Data File Path Configuration")
    print("=" * 60)
    print("\nPlease provide the paths to your data files.")
    print("You can press Enter to skip a file if you don't have it.\n")
    
    paths = {}
    
    # VN-Index 2003-2023
    vnindex_path = input("Path to VNINDEX-2003-2023.csv (or press Enter to skip): ").strip()
    if vnindex_path:
        paths["vnindex_2003_2023"] = vnindex_path
    
    # VN-Index 2022-2024
    vnindex2_path = input("Path to VNINDEX-20222024.csv (or press Enter to skip): ").strip()
    if vnindex2_path:
        paths["vnindex_2022_2024"] = vnindex2_path
    
    # Dow Jones
    dow_path = input("Path to DowJone20222024.csv (or press Enter to skip): ").strip()
    if dow_path:
        paths["dowjones_2022_2024"] = dow_path
    
    # VCB
    vcb_path = input("Path to VCB.csv (or press Enter to skip): ").strip()
    if vcb_path:
        paths["vcb"] = vcb_path
    
    # Macroeconomics
    macro_path = input("Path to P_Data_Extract_From_World_Development_Indicators (2).xlsx (or press Enter to skip): ").strip()
    if macro_path:
        paths["macroeconomics"] = macro_path
    
    # Interest Rate
    rate_path = input("Path to Rate.xlsx (or press Enter to skip): ").strip()
    if rate_path:
        paths["interest_rate"] = rate_path
    
    # Generate config code
    print("\n" + "=" * 60)
    print("Add this to your config/settings.py or update DATA_PATHS:")
    print("=" * 60)
    print("\nfrom pathlib import Path")
    print("\nDATA_PATHS = {")
    for key, value in paths.items():
        print(f'    "{key}": Path(r"{value}"),')
    print("}\n")
    
    # Save to JSON for reference
    config_file = Path("data_paths_config.json")
    with open(config_file, 'w') as f:
        json.dump({k: str(v) for k, v in paths.items()}, f, indent=2)
    print(f"Configuration saved to {config_file}")
    print("You can load this later or manually update config/settings.py")


if __name__ == "__main__":
    setup_data_paths()




