spacetime "Ellis wormhole"
description "A traversable Ellis-Bronnikov wormhole in conformally flat isotropic coordinates."
coords t x y z
param a = 1 in [0.2, 3] "Throat radius"

# Massless Ellis-Bronnikov wormhole:
#   ds^2 = -dt^2 + dl^2 + (l^2 + a^2) dOmega^2,  l in (-inf, inf)
# Substituting l = rho - a^2 / (4 rho) with rho = |x| in (0, inf) gives the
# conformally flat chart ds^2 = -dt^2 + W^2 (dx^2 + dy^2 + dz^2), where
#   rho -> inf  is infinity of our universe (l -> +inf),
#   rho = a/2   is the throat (l = 0, circumference radius a),
#   rho -> 0    is infinity of the other universe (l -> -inf).
let rho2 = x^2 + y^2 + z^2
let W = 1 + a^2 / (4*rho2)

g t t = -1
g x x = W^2
g y y = W^2
g z z = W^2

exit rho2 < (0.02*a)^2 "other side"
scale = a
