"""The length must come from an independent source, in millimetres."""
import math
def check(source,options):
    span=float(options['span_mm'])
    measured=max(source['extent_mm'])
    if not (math.isfinite(span) and span>0 and abs(measured-span)<=.00002):
        raise ValueError('source extent disagrees with reference length in mm')
