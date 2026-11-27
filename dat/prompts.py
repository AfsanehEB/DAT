"""Text prompts used in the paper.

For each binary dataset:
    classes:     [prompt for y=0, prompt for y=1]
    groups:      {(y, a): group prompt}
    attributes:  [prompt for a=0, prompt for a=1]   (zero-shot attribute inference, DAT*)
"""

PROMPTS = {
    "waterbirds": {
        "classes": ["a photo of a landbird", "a photo of a waterbird"],
        "groups": {
            (0, 1): "a photo of a landbird in water",
            (1, 0): "a photo of a waterbird in land",
            (0, 0): "a photo of a landbird in land",
            (1, 1): "a photo of a waterbird in water",
        },
        "attributes": ["a photo with a land background", "a photo with a water background"],
    },
    "celeba": {
        "classes": ["a photo of a celebrity with dark hair", "a photo of a celebrity with blonde hair"],
        "groups": {
            (0, 1): "a photo of a male celebrity with dark hair",
            (1, 0): "a photo of a female celebrity with blonde hair",
            (0, 0): "a photo of a Female celebrity with dark hair",
            (1, 1): "a photo of a Male celebrity with blonde hair",
        },
        "attributes": ["A photo of a female", "A photo of a male"],
    },
    "isic": {
        "classes": ["This is a benign lesion", "This is a malignant lesion"],
        "groups": {
            (0, 1): "This is a benign lesion with color patch",
            (1, 0): "This is a malignant lesion with no color patch",
            (0, 0): "This is a benign lesion with no color patch",
            (1, 1): "This is a malignant lesion with color patch",
        },
        "attributes": ["There exists no color patch", "There exists a color patch"],
    },
    "covid": {
        "classes": ["an X-ray image of a chest without Pneumonia", "an X-ray image of a chest with Pneumonia"],
        "groups": {
            (0, 1): "an X-ray image of a chest without Pneumonia from a male",
            (1, 0): "an X-ray image of a chest with Pneumonia from a female",
            (0, 0): "an X-ray image of a chest without Pneumonia from a female",
            (1, 1): "an X-ray image of a chest with Pneumonia from a male",
        },
        "attributes": ["An X-ray image from a female", "An X-ray image from a male"],
    },
}

# AltCLIP on Waterbirds was run with a trailing period on class / group prompts.
PROMPT_OVERRIDES = {
    ("waterbirds", "AltCLIP"): {
        "classes": [p + "." for p in PROMPTS["waterbirds"]["classes"]],
        "groups": {g: p + "." for g, p in PROMPTS["waterbirds"]["groups"].items()},
    },
}


def get_prompts(dataset: str, model_name: str) -> dict:
    p = dict(PROMPTS[dataset])
    p.update(PROMPT_OVERRIDES.get((dataset, model_name), {}))
    return p


# --------------------------------------------------------------------------- FMoW
FMOW_CLASSES = [
    "airport", "airport_hangar", "airport_terminal", "amusement_park", "aquaculture", "archaeological_site",
    "barn", "border_checkpoint", "burial_site", "car_dealership", "construction_site", "crop_field", "dam",
    "debris_or_rubble", "educational_institution", "electric_substation", "factory_or_powerplant",
    "fire_station", "flooded_road", "fountain", "gas_station", "golf_course", "ground_transportation_station",
    "helipad", "hospital", "impoverished_settlement", "interchange", "lake_or_pond", "lighthouse",
    "military_facility", "multi-unit_residential", "nuclear_powerplant", "office_building",
    "oil_or_gas_facility", "park", "parking_lot_or_garage", "place_of_worship", "police_station", "port",
    "prison", "race_track", "railway_bridge", "recreational_facility", "road_bridge", "runway", "shipyard",
    "shopping_mall", "single-unit_residential", "smokestack", "solar_farm", "space_facility", "stadium",
    "storage_tank", "surface_mine", "swimming_pool", "toll_booth", "tower", "tunnel_opening",
    "waste_disposal", "water_treatment_facility", "wind_farm", "zoo",
]

# Region phrases, indexed by region id as in the paper runs.
FMOW_REGIONS = ["Over Europe", "Over Asia", "Over America", "Over Africa", "Over Oceania"]
