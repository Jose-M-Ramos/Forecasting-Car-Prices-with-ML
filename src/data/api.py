import requests, re, json, time
import polars as pl
from datetime import datetime

makes = ["bmw", "chevrolet", "dodge", "ford", "honda", "hyundai", "jeep", "nissan", "subaru", "toyota", "volkswagen"]
years = range(2003, 2021)

all_trims = []
headers = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.carqueryapi.com"
}

for make in makes:
    for year in years:
        url = f"https://www.carqueryapi.com/api/0.3/?callback=?&cmd=getTrims&make={make}&min_year={year}&max_year={year}&sold_in_us=1"
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            print(f" {make} {year} returned {response.status_code}")
            continue

        try:
            json_str = re.sub(r'^[^(]*\(|\);?$', '', response.text.strip())
            data = json.loads(json_str)
        except Exception as e:
            print(f" Error parsing JSON for {make} {year}: {e}")
            continue

        if "error" in data and "access has been denied" in data["error"].lower():
            print(f" Access denied for {make} {year} — backing off for 10 seconds...")
            time.sleep(10)
            continue

        trims = data.get("Trims", [])
        if not trims:
            print(f"🔍 Debug: {make} {year} response: {data}")
        else:
            all_trims.extend(trims)

        print(f" {make} {year}: {len(trims)} trims")
        time.sleep(2)

# Build the full Polars DataFrame
df_full = pl.DataFrame(all_trims)

# Save the full dataset
full_output_file = f"Carquery_API_2003-2020.csv"
df_full.write_csv(full_output_file)

print(f"\n Saved full dataset with {df_full.height} rows and {df_full.width} columns to {full_output_file}")
