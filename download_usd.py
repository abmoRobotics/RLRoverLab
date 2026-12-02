import os
import gdown
import zipfile

def main():
    # Get the script directory (repo root)
    script_dir = os.path.dirname(__file__)

    # Define the download URL and zip file path
    url = "https://drive.google.com/uc?id=1VXFTD2OgHcsQL_ifO81AzD2HDkA98h93"
    zip_filename = "terrain_assets.zip"
    zip_path = os.path.join(script_dir, zip_filename)

    # Download the zip file
    downloaded = gdown.download(url, output=zip_path, quiet=False)
    if downloaded is None:
        raise RuntimeError("Terrain asset download failed. Check the Google Drive link and file permissions.")
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError("Downloaded terrain_assets.zip is not a ZIP archive. Google Drive may have returned an error page.")

    # Unzip to repo root
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(script_dir)

    # Delete the zip file
    os.remove(zip_path)

if __name__ == "__main__":
    main()
