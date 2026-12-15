from Generate_Catalog import *
from Generate_Spectra import *
from MJ_confusion_functions import *
from Galaxy_Functions import *
import numpy as np
import matplotlib.pyplot as plt

def Draw_Stack(MHI, W50, z, ra, dec, trails=1):
    DC = cosmo.comoving_distance(z).to_value(u.Mpc)
    H0 = 70 #u.km/s / Mpc

    D_beam = phys_size((beam/60.)*numpy.pi/180.,z)
    # calculate how number of sources in beam 
    N = N_exp(DC,z,[np.log10(MHI)],[np.log10(W50)],D_beam/2,1000)
    #print("N is ", N)
    beam_ang = (beam/60.)*(1+z)
    #print(f"angular beam at z={z} is {beam_ang} degrees")

    logMHI = np.linspace(5, 12, 100000)
    himf = HIMF(logMHI)
    pdf = himf / np.sum(himf)
    MHIs = np.random.choice(logMHI, size=int(N), p=pdf)

    logMHI = np.logspace(5,12,100000)
    ra1 = ra - (beam_ang/2)
    ra2 = ra + (beam_ang/2)
    dec1 = dec - (beam_ang/2)
    dec2 = dec + (beam_ang/2)
    Delta_D = (W50*(1+z))/(2*H0)
    #print("Delta D is ", Delta_D)
    D1 = DC - Delta_D
    D2 = DC + Delta_D
    solidang = solid_angle(dec1, dec2, ra1, ra2)
    #print("solidnagle is ", solidang)
    zinterp = build_z_interp(0, 1)

    samples = Draw_Samples(int(N), logMHI, ra1, ra2, dec1, dec2, D1, D2, zinterp, solidang)
    # MHIs = samples[:,0]
    #MHI_stack = np.sum(10**MHIs)
    #MHI_lim = det_lim_gen(np.log(25.),DC,z)
    #print("MHI_lim from Jones is ", MHI_lim)
    #MHI_lim = estimate_MHImax(z=z, sigma=6, RMS_chan=0.3,  DeltaV=25, chan_width=width_vel2freq(5))
    #print("MHI_lim from ME is ", np.log10(MHI_lim))

    #print("MHI det is", np.log10(MHI))
    #print("MHI_stack is ", np.log10(MHI_stack))
    #print("Error in mass", (MHI_stack+MHI)/MHI)
    return samples

def Mstack_Jones2016(z, beam, zevo=False):
    v_win = 300
    H0 = 70
    O_m = 0.2814
    O_L = 1.-O_m
    c = 299792.458 #km/s
    O_HI = 3.9E-4
    G = 6.67E-11

    rho_c_0 = 3.*((H0/3.086E19)**2.)/(8.*numpy.pi*G)
    rho_HI_0 = O_HI*rho_c_0*(((3.086E22)**3.)/2.E30) #M_sol/Mpc^3

    DC = cosmo.comoving_distance(z).to_value(u.Mpc)
    D_beam = phys_size((beam/60.)*numpy.pi/180.,z)
    if zevo:
        z_evo = E(z_list)**2.
    else:
        z_evo = 1

    v_eff = m_av_mod(v_win/H0,D_beam/2.,1)
    Mstack = z_evo*v_eff*rho_HI_0
    return Mstack

def plot_beamsize():
    z_list = np.arange(1e-3, 1, 1e-2)
    beam = 4
    D_beam = np.zeros(len(z_list))
    for i in np.arange(len(z_list)):
        D_beam[i] = phys_size((beam/60.)*numpy.pi/180.,z_list[i])
    plt.figure()
    plt.plot(z_list, D_beam)
    plt.show()


def combined_spectra(MHI, W50, z, ra, dec, RMS_Jy, faxis, trails=1):
    samples = Draw_Stack(MHI, W50, z, ra, dec)
    f_array = []
    Sf_array = []
    #plt.figure()
    for gal in samples:
        MHI = gal[0] ; W50 = gal[3] ; z = gal[8] 
        SNR_int, f, Sf, S_int = Generate_Spectra(MHI, W50, z, RMS_Jy, faxis=faxis)
        f_array.append(f)
        Sf_array.append(Sf)
        #plt.plot(f, Sf)
    #plt.show()
    return f_array, Sf_array

#combined_spectra(10**10.5, W50=600, z=0.3, ra=45, dec=45, RMS_Jy=0.3e1-3, faxis=None)
if __name__ == "__main__":
    #Draw_Stack(10**10.5, W50=600, z=0.3, ra=45, dec=45)
    plot_beamsize()