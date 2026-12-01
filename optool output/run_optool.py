import numpy as np
import os
import optool
from matplotlib import pyplot as plt


print('Grain type (eg, gra) :')
dust_type = input()

print('Min grain size in microns : ')
minsize = input()

print('Max grain size in microns : ')
maxsize = input()

print('Power law (Leave blank for MRN) : ')
power = input()

print('Bins-per-decade :')
bin_num = input()

if dust_type == '':
  dust_type == 'gra'

if minsize == '':
  minsize = 0.005

if maxsize == '':
  maxsize = 2.5

if power == '':
  power = 3.5

if bin_num == '':
  bin_num = 15


p = optool.particle(f"~/optool/optool {dust_type} 1.0 -a {minsize} {maxsize} {power} {bin_num}  -mie")

#p = optool.particle(f"~/optool/optool gra 1.0 -a 0.005 2.5 15 -mie")


p.computemean(tmin=1.,tmax=1500.,ntemp=300)
p.plot()
plt.show()