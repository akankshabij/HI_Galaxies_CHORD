from Generate_Catalog import *
from Generate_Spectra import *
from MJ_confusion_functions import *
from Galaxy_Functions import *
import numpy as np
import matplotlib.pyplot as plt
from mpmath import gammainc

def draw_logW(logM, rng):
    mu = np.maximum(np.log10(25.), 0.32184878*logM - 0.72761855)
    beta = np.minimum(-0.01580308*logM + 0.31601693,
                      -0.05778951*logM + 0.72890471)
    S = lambda x: np.exp(-np.exp((x - mu)/beta))     # P(logW > x), untruncated
    v = rng.uniform(S(3.), S(np.log10(25.)))
    return mu + beta*np.log(-np.log(v))

def draw_logW2(logM, rng):
    W50_grid = np.arange(np.log10(25), 3, 1e-3)
    N = logM.shape[0]
    lg_W50s = np.zeros(N)
    for i in np.arange(N):
        w_pdf = p_w_m(w=W50_grid,m=logM[i])
        w_pdf_norm = w_pdf/(w_pdf.sum())
        lg_W50s[i] = np.random.choice(W50_grid, size=1, p=w_pdf_norm)
    return lg_W50s

def eta_2DCF(kappa, beta):
    r0 = 9.05 # Mpc
    a = 0.641
    b = 1/a
    gamma = -1.13

    eta = ((1/r0)*np.sqrt(kappa**2/a**2 + beta**2/b**2))**gamma
    return eta

def draw_kappa_beta(n, R, L):
    """R: cylinder radius, L: half-length (both proper Mpc)."""
    alpha, a = -1.13210593, 0.64058959
    rng = numpy.random.default_rng()

    # fraction of pairs that come from the uniform "1" term
    f_unif = 2.*numpy.pi*R**2*L / m_av_mod(L, R, 1)
    n_unif = rng.binomial(n, f_unif)

    kappa = R*numpy.sqrt(rng.random(n_unif))
    beta = rng.uniform(-L, L, n_unif)

    # clustered part: a spherical power law in (kappa/a, a*beta)
    r_max = numpy.hypot(R/a, a*L)
    while kappa.size < n:
        r = r_max*rng.random(100000)**(1./(3.+alpha))
        mu = rng.uniform(-1., 1., r.size)
        k = a*r*numpy.sqrt(1. - mu**2)
        b = r*mu/a
        ok = (k <= R) & (numpy.abs(b) <= L)
        need = n - kappa.size
        kappa = numpy.append(kappa, k[ok][:need])
        beta = numpy.append(beta, b[ok][:need])

    order = rng.permutation(n)     # mix the two populations
    return kappa[order], beta[order]

def Draw_confused(W50, z, R):
    H0 = 70
    H_z = H0*E(z)
    #H_z = H0
    rng = np.random.default_rng()
    DC = co_dist(z)
    L_max = (W50 + 1000.)/(2*H_z)
    V_max = m_av_mod(L_max, R, 1)
    n = galaxy_density()*E(z)**2 # number density of HI galaxies from integrating Schechter function
    N = rng.poisson(n*V_max) # number of galaxies to draw
    
    pdf = HIMF_Jones2018(MHI_grid)/(HIMF_Jones2018(MHI_grid).sum())
    MHIs = np.random.choice(MHI_grid, size=N, p=pdf)
    lg_W50s = draw_logW(np.log10(MHIs), rng)
    W50s = 10**lg_W50s
    kappa, beta = draw_kappa_beta(N, R, L_max) 
    W_tot = W50+W50s
    mask = np.abs(beta) < W_tot/(2*H_z) # beta is delta D from galaxy, can be negative
    MHI_draw = MHIs[mask]
    W50_draw = W50s[mask]
    delta_z = (1+z)*H_z*beta[mask]/(c.c.to_value(u.km/u.s))
    z_draw = z + delta_z
    return MHI_draw, W50_draw, z_draw, kappa[mask]

def check_average(MHI, W50, z, trials=1000):
    H0 = 70 #u.km/s / Mpc
    DC = co_dist(z)
    D_beam = phys_size((beam/60.)*numpy.pi/180.,z)
    # calculate how number of sources in beam 
    N = N_exp(DC,z,[np.log10(MHI)],[np.log10(W50)],D_beam/2,N_rands=1000)
    #print("N is ", N)
    MHI_sum = np.zeros(trials)
    N_avg = np.zeros(trials)
    for i in np.arange(trials):
        MHI_draw, _, _, _ = Draw_confused(W50, z, D_beam/2)
        MHI_sum[i] = np.sum(MHI_draw)
        N_avg[i] = len(MHI_draw)
    MHI_avg = np.mean(MHI_sum)
    #print("MHI_avg is ", np.log10(MHI_avg))
    #print("Navg is ", np.mean(N_avg))


def plot_clustering(n, R, L):
    kappa, beta = draw_kappa_beta(n, R, L)

    edges = np.linspace(-0.65, 0.95, 20)                 # 0.1 dex bins
    H, _, _ = np.histogram2d(np.log10(kappa), np.log10(np.abs(beta)),
                            bins=[edges, edges])

    s = 10**edges
    V_bin = np.outer(np.pi*np.diff(s**2), 2*np.diff(s))  # factor 2 for +/- beta
    n_mean = n / m_av_mod(L, R, 1)
    xi_est = H/(n_mean*V_bin) - 1

    log_xi = np.full_like(xi_est, np.nan)
    log_xi[xi_est > 0] = np.log10(xi_est[xi_est > 0])

    plt.figure()
    plt.pcolormesh(edges, edges, log_xi.T, cmap='hot_r', vmin=-1, vmax=2)
    plt.colorbar(label=r'$\log\,\xi(\kappa,\beta)$')
    plt.xlabel('log(kappa/Mpc)')
    plt.ylabel('log(beta/Mpc)')
    plt.show()

def combined_spectra(MHI, W50, z, ra, dec, RMS_Jy, faxis, trails=1):
    #samples = Draw_Stack(MHI, W50, z, ra, dec)
    H0 = 70 #u.km/s / Mpc
    DC = co_dist(z)
    CHORD_beam = 4
    D_beam = phys_size((CHORD_beam/60.)*numpy.pi/180.,z)
    # calculate how number of sources in beam 
    N = N_exp(DC,z,[np.log10(MHI)],[np.log10(W50)],D_beam/2,N_rands=10000)
    #print("N is ", N)
    MHI_draw, W50_draw, z_draw, kappa = Draw_confused(W50, z, D_beam/2)
    f_array = []
    Sf_array = []
    M_sum=0
    #print("from draw 'N' is ", len(MHI_draw))

    for i in np.arange(len(MHI_draw)):
        M_sum += MHI_draw[i]
        SNR_int, f, Sf, S_int = Generate_Spectra(MHI_draw[i], W50_draw[i], z_draw[i], RMS_Jy, faxis=faxis)
        f_array.append(f)
        Sf_array.append(Sf)
        # if np.abs(np.log10(MHI) - np.log10(get_MHI_freq(f, Sf, z=z))) > 3:
        #     plt.figure()
        #     plt.plot(f, Sf)
        #     plt.show()
        #     print("MHI is ", MHI)
        #     print("W50 is ", W50)
        #     print("z is ", z)
        #     print("RMS_Jy is ", RMS_Jy)
        #     print("MHI from catalog is ", np.log10(MHI))
        #     print("MHI from integral is ", np.log10(get_MHI_freq(f, Sf, z=z)))
        #plt.plot(f, Sf)
    #plt.show()
    #print("combined spectra Msum is ", np.log10(M_sum))
    return f_array, Sf_array

def Draw_Stack(MHI, W50, z, ra, dec, trails=1):
    #DC = cosmo.comoving_distance(z).to_value(u.Mpc)
    H0 = 70 #u.km/s / Mpc
    DC = co_dist(z)
    D_beam = phys_size((beam/60.)*numpy.pi/180.,z)
    # calculate how number of sources in beam 
    N = N_exp(DC,z,[np.log10(MHI)],[np.log10(W50)],D_beam/2,N_rands=1000)
    print("N is ", N)
    beam_ang = (beam/60.)*(1+z)
    #print(f"angular beam at z={z} is {beam_ang} degrees")

    # logMHI = np.linspace(5, 12, 100000)
    # himf = HIMF(logMHI)
    # pdf = himf / np.sum(himf)
    # MHIs = np.random.choice(logMHI, size=int(N), p=pdf)
    # print("MHI sum is ", np.sum(MHIs))

    logMHI = np.logspace(5,12,100000)
    ra1 = ra - (beam_ang/2)
    ra2 = ra + (beam_ang/2)
    dec1 = dec - (beam_ang/2)
    dec2 = dec + (beam_ang/2)
    Delta_D = (W50)/(2*H0*E(z))
    #print("Delta D is ", Delta_D)
    D1 = DC - Delta_D
    D2 = DC + Delta_D
    solidang = solid_angle(dec1, dec2, ra1, ra2)
    #print("solidnagle is ", solidang)
    zinterp = build_z_interp(0, 1)

    samples = Draw_Samples(int(N), logMHI, ra1, ra2, dec1, dec2, D1, D2, zinterp, solidang)
    MHIs = samples[:,0]
    MHI_stack = np.sum(MHIs)
    #MHI_lim = det_lim_gen(np.log(25.),DC,z)
    #print("MHI_lim from Jones is ", MHI_lim)
    #MHI_lim = estimate_MHImax(z=z, sigma=6, RMS_chan=0.3,  DeltaV=25, chan_width=width_vel2freq(5))
    #print("MHI_lim from ME is ", np.log10(MHI_lim))

    #print("MHI det is", np.log10(MHI))
    print("MHI_sum is ", np.log10(MHI_stack))
    #print("Error in mass", (MHI_stack+MHI)/MHI)
    return samples

def Mstack_Jones2016(z, beam, zevo=True):
    v_win = 300
    H0 = 70
    #O_m = 0.2814
    O_m = 0.315
    O_L = 1.-O_m
    c = 299792.458 #km/s
    O_HI = 3.9E-4
    G = 6.67E-11

    rho_c_0 = 3.*((H0/3.086E19)**2.)/(8.*numpy.pi*G)
    rho_HI_0 = O_HI*rho_c_0*(((3.086E22)**3.)/2.E30) #M_sol/Mpc^3

    DC = cosmo.comoving_distance(z).to_value(u.Mpc)
    D_beam = phys_size((beam/60.)*numpy.pi/180.,z)
    if zevo:
        z_evo = E(z)**2.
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

def check_Mdet_W50det(z, MHI, W50, RMS_mJy, sigma=6):
    chan_width = width_vel2freq(5)
    DL = cosmo.luminosity_distance(z).to_value(u.Mpc)
    MHI_det = estimate_MHImax(z, sigma=sigma, RMS_chan=RMS_mJy, DeltaV=W50, chan_width=chan_width)
    print("MHI_det is ", np.log10(MHI_det))
    MHI_det_Jones = det_lim_gen_Jones(w=np.log10(W50),D=DL,z=z,f_b=1.)
    print("MHI det Jones is ", MHI_det_Jones)
    W50_det =  estimate_W50det(MHI_det, z, RMS_mJy=RMS_mJy, sigma=sigma, chan_width=chan_width)
    print("W50 det is", W50_det)
    W50_det_Jones = w_for_det_gen_JonesModified(m=np.log10(MHI_det),D=DL,z=z,f_b=1)
    print("W50 Jones det is", 10**W50_det_Jones)

    W50_det = estimate_W50det(MHI, z, RMS_mJy=RMS_mJy, sigma=sigma, chan_width=chan_width)
    print("W50 det is", W50_det)
    W50_det_Jones = w_for_det_gen_JonesModified(m=np.log10(MHI),D=DL,z=z,f_b=1)
    print("W50 Jones det is", 10**W50_det_Jones)
    MHI_det = estimate_MHImax(z, sigma=sigma, RMS_chan=RMS_mJy, DeltaV=W50_det, chan_width=chan_width)
    print("MHI_det is ", np.log10(MHI_det))
    MHI_det = det_lim_gen_Jones(w=np.log10(W50_det),D=DL,z=z,f_b=1.)
    print("MHI_det is ", MHI_det)
    


#combined_spectra(10**10.5, W50=600, z=0.3, ra=45, dec=45, RMS_Jy=0.3e1-3, faxis=None)
#if __name__ == "__main__":
    #check_average(MHI=10**10, W50=100, z=0.08, trials=5000)
    #plot_clustering(n=100000, R=10, L=10)
    #Draw_confused(W50=700, z=0.3, R=3)
    #Draw_Stack(10**10, W50=700, z=0.3, ra=45, dec=45)
    #plot_beamsize()
    #check_Mdet_W50det(z=0.1, MHI=10**10, W50=100, RMS_mJy=0.3, sigma=6)