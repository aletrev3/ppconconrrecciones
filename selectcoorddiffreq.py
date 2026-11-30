#build invariant y micrograph.cpp 
from dataclasses import dataclass
import starfile

@dataclass

class Coord:
    id: int
    x: int
    y: int
    z: int
    """
STRUCTURE TO STORE COORDINATES OF DETECTED PARTICLES"""
   # label: int
   # valid: bool       
    cost: float      
    status: int = 1
   # scoreVar: float 
   # scoreGini: float
    def coord_l(image_pos):
    

        df = starfile.read(image_pos)   

        rows = [Coord(id=i, x=int(r.xcoor), y=int(r.ycoor), z=int(r.zcoor), cost = 1)
        for i, r in enumerate(df.itertuples())]


        return rows

