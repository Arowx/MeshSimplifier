"""Download the Khronos glTF sample models used by the benchmark into benchmark/assets/.

The models come from https://github.com/KhronosGroup/glTF-Sample-Assets and keep their own
licences (see each model's README there); they are not redistributed in this repository.
"""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Duck", "BoomBox", "DamagedHelmet", "CesiumMan", "BarramundiFish", "WaterBottle",
          "Corset", "AntiqueCamera", "Lantern", "SheenChair", "ToyCar"]
URL = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/{0}/glTF-Binary/{0}.glb"

if __name__ == "__main__":
    out = os.path.join(HERE, "assets")
    os.makedirs(out, exist_ok=True)
    for m in MODELS:
        path = os.path.join(out, m + ".glb")
        if os.path.exists(path):
            print("have", m)
            continue
        print("fetching", m)
        urllib.request.urlretrieve(URL.format(m), path)
