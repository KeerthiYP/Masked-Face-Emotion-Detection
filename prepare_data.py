import zipfile, shutil, os

zip_path = "My_JAFFE.zip"

with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall()

if os.path.exists("train3"):
    shutil.rmtree("train3")
if os.path.exists("test3"):
    shutil.rmtree("test3")

shutil.copytree("My_JAFFE/train", "train3")
shutil.copytree("My_JAFFE/test", "test3")

print("✅ Dataset ready: train3/ and test3/ created.")
