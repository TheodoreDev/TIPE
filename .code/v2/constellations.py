import pygame
import numpy as np
import random
import sys
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
from math import *

from satellites import Satellite


# Constellation catalog ([N_planes, N_per_plane, H])
SATCONST_CATALOG = {
  "OneWeb" : [12, 49, 1200, 87.9],
  "Iridium" : [6, 11, 780, 86.4],
}


# -------------------------------
# LOAD/CREATE THE SATELLITE CONSTELLATION
# -------------------------------

def generateWalker(N_planes, N_per_plane, orbital_params):
  N_PLANES = N_planes
  N_PER_PLANE = N_per_plane  # N_planes * N_per_plane = number of sat in the constellation
  INCLINATION = orbital_params["INCLINATION"]
  raan_span = 180 if 80.0 <= INCLINATION <= 100.0 else 360.0    # Walker star or walker delta

  satellites = []
  for p in range(N_PLANES):
      raan = p * (raan_span / N_PLANES)  # Spaced plan of de 180°/12 = 15°
      for s in range(N_PER_PLANE):
          # Shift between two plans (F parametre of Walker)
          walker_offset = (p * 360.0 / N_PER_PLANE) / N_PLANES
          phase = s * (360.0 / N_PER_PLANE) + walker_offset + p*25
          satellites.append(Satellite(
              inclinaison=INCLINATION,
              raan=raan,
              altitude_km=orbital_params['H'],
              phase=np.radians(phase)
          ))
  return satellites
  

def generateRandom(seed=0):
    T = random.randint(6, 900)
    altitude = random.randint(700, 2400)
    rng = np.random.default_rng(seed)
    sats = []
    for _ in range(T):
        inc = np.degrees(np.arccos(rng.uniform(-1, 1)))
        raan = rng.uniform(0, 360)
        phase = rng.uniform(0, 2 * np.pi)
        sats.append(Satellite(inc, raan, altitude, phase=phase))
    return sats, altitude


def generateRandomWalker(seed):
    T = random.randint(6, 900)
    altitude = random.randint(700, 2400)
    rng = np.random.default_rng(seed)
    sats = []
    N_planes = random.randint(3, 20)
    N_per_plane = max(1, T // N_planes)
    orbital_params = {
        "INCLINATION" : np.degrees(np.arccos(rng.uniform(-1, 1))),
        "RAAN" : 0,
        "H" : altitude
    }
    return generateWalker(N_planes, N_per_plane, orbital_params), altitude, N_planes, N_per_plane, orbital_params
    

def generateFromCatalog():
    pass