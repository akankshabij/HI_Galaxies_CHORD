from MJ_confusion_functions import *
from CHORD_Sensitivity import *
from Galaxy_Functions import *

import numpy as np
from matplotlib.pyplot import cm
from matplotlib.lines import Line2D
import matplotlib as mpl
import sys
sys.path.append('/Users/akankshabij/Documents/PhD/Scripts/HI_stack_confusion/code')
import Galaxy_Functions as gf
from Confused_spectra import *

z_step = 1000./300000.
zstart=z_step/2
z_list = numpy.arange(zstart,1,z_step)

def compare_confusion_zwidths():
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.6,z_step)

    fracz_Mdet = np.load("fracz_Mdet_z0p6_zstep500.npy")
    fracz_M0p1 = np.load("fracz_M0p1_z0p6_zstep500.npy")
    fracz_Mdet_z = np.load("fracz_Mdet_z0p6_zstep500_zwidths.npy")
    fracz_M0p1_z = np.load("fracz_M0p1_z0p6_zstep500_zwidths.npy")

    plt.figure()
    plt.plot(z_list, fracz_Mdet, color='black')
    plt.plot(z_list, fracz_Mdet_z, color='red', linestyle='--')
    plt.plot(z_list, fracz_M0p1, color='blue')
    plt.plot(z_list, fracz_M0p1_z, color='red', linestyle='--')
    plt.show()

def fracConfusion_z(radius=False):
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.25,z_step)
    p_list = numpy.zeros(len(z_list))

    for i in range(len(p_list)):
        sys.stdout.write('\r')
        sys.stdout.write(str(int((i+1)*100./float(len(p_list))))+'% complete')
        sys.stdout.flush()
        
        D = co_dist(z_list[i])
        
        D_beam = phys_size((beam/60.)*numpy.pi/180.,z_list[i]) # beam diameter
        if radius:
            D_beam = D_beam/2 # beam radius
        p_list[i], _ = P_blend(D,z_list[i],D_beam,N_rands=100000,den=False,RFI=False,M_det=False,M_62=False,Ms_01=False,M_01=True)
    
    plt.figure()
    plt.plot(z_list, p_list)
    plt.show()

    np.save("WALLABY_fracz_M01_z0p25_zstep500.npy", p_list)

def plot_fracz_combined():
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.6,z_step)
    #fracz_Mdet = np.load("fracz_Mdet_z0p6_zstep500.npy")
    #fracz_M0p1 = np.load("fracz_M0p1_z0p6_zstep500.npy")
    #fracM_Mdet = np.load('fractionBlends_Detection_zwidths.npy')
    #fracM_M0p1 = np.load('fractionBlends_10pDetection_zwidths.npy')
    fracz_Mdet = np.load("fracz_Mdet_z0p6_zstep500_radius.npy")
    fracz_M0p1 = np.load("fracz_M0p1_z0p6_zstep500_radius.npy")
    #frac_Msum = np.load("Mstack_Mlim_trials.npy")
    frac_MstackMlim = np.load("Mstack_Mlim_trials.npy")
    frac_MstackMlim_error = np.load("Mstack_Mlim_1000.npy")
    fracM_Mdet = np.load('fractionBlends_Detection_radius.npy')
    fracM_M0p1 = np.load('fractionBlends_10pDetection_radius.npy')
    #print("shape is", frac_MstackMlim.shape)
    #z_step_err = 500./300000.
    #z_list_err = numpy.arange(z_step_err/2,1,z_step_err)
    #Sint_runs = np.load('Sint_1000runs_allz.npy')[0:360,:]
    mean = np.mean(frac_MstackMlim, axis=1)
    error = np.std(frac_MstackMlim_error, axis=1)
    #error[error==0]=1
    #print("error is ", error)

    mpl.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 10
    })
    
    fig, ax = plt.subplots(1,2, figsize=[10,4], dpi=300)
    #ax2 = ax[0].twinx()
    #ax[0].fill_between(z_list, mean-error, mean+error, alpha=0.3, color='gray')
    ax[0].plot(z_list, fracz_Mdet, color='Red', linewidth=3, linestyle='--', label='Rate of confusion between detections')
    ax[0].plot(z_list, fracz_M0p1, color='blue', alpha=0.5, linewidth=1.8, linestyle='-', label='Rate of confusion between a detection and $\geq 0.1\,M_{\mathrm{det}}$')
    ax[0].plot(z_list, mean, color='black', alpha=0.7, linestyle='-.', linewidth=2.5, label='$M_{\mathrm{stack}} / M_{\mathrm{lim}}$')

    ax[0].legend(loc='upper right', fontsize=8)
    #ax2.legend(loc='upper right')
    #ax[0].set_ylim(0, 0.82)
    ax[0].set_ylim(0, 1.5)
    #ax[0].set_yticks([0,0.2,0.4,0.6,0.8])
    #ax2.set_yticks([0,0.2,0.4,0.6,0.8])
    ax[0].set_xlabel('Redshift')
    ax[0].set_ylabel('Contamination fraction')
    ax[0].set_xlim(-0.015, 0.5)
    #ax2.set_ylabel('Fractional Mass')

    colors = cm.get_cmap('viridis')(np.linspace(0, 1, 4))
    z_step = 1000./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,1,z_step)
    z_bins = [0,0.009,0.1,0.3,0.6]
    binwidth = 0.3
    bins = numpy.arange(5,11,binwidth)
    mid_bins = (bins[1:] + bins[:-1])*0.5
    for i in [1,2,0,3]: #range(len(z_bins)-1): 
        if i==0:
            label = 'D < 40 Mpc'
        elif i==1:
            label = 'D > 40 Mpc, z < 0.1'
        else:
            label=f'{z_bins[i]} < z < {z_bins[i+1]}'
        #ax[1].plot(mid_bins, fracM_Mdet[i], label=label, color=colors[i])
        #ax[1].plot(mid_bins, fracM_M0p1[i], label=label, color=colors[i], linestyle='--', alpha=0.4)
        ax[1].bar(mid_bins, fracM_Mdet[i], label=label, color=colors[i], width=binwidth) #edgecolor=colors[i], linewidth=2)#, edgecolor=color[i], facecolor='None')
        stair_label = r'$\geq 0.1M_{\mathrm{det}}$' if i == 0 else "_nolegend_"
        #ax[1].plot(0,0,linewidth=2, linestyle='--', color='black', label=stair_label)
        ax[1].stairs(fracM_M0p1[i], bins, color=colors[i], linewidth=2, linestyle='--', label=stair_label)
        #ax[1].step(mid_bins, fracM_M0p1[i], where='mid', color=colors[i], linewidth=2)

    handles, labels = ax[1].get_legend_handles_labels()
    order = []
    for i in range(len(z_bins) - 1):
        if i == 0:
            label = 'D < 40 Mpc'
        elif i == 1:
            label = 'D > 40 Mpc, z < 0.1'
        else:
            label = f'{z_bins[i]} < z < {z_bins[i+1]}'
        order.append(label)

    bar_handles = [handles[labels.index(o)] for o in order]
    stairs_handle = handles[labels.index(r'$\geq 0.1M_{\mathrm{det}}$')]

    # Combine everything
    final_handles = bar_handles + [stairs_handle]
    final_labels = order + [r'$\geq 0.1M_{\mathrm{det}}$']

    ax[1].legend(final_handles, final_labels, loc='upper left')

    #plt.legend()
    #plt.title('Confused with galaxy with atleast 10% of MHI')
    ax[1].set_xlabel('log($M_{\mathrm{HI}}/M_{\odot}$)')
    ax[1].set_ylabel('Fraction of Sources in blends')
    ax[0].grid(True, linewidth=0.4)
    ax[1].grid(True, linewidth=0.4)
    plt.tight_layout()
    plt.savefig('Plots/Confusion_paperPlot.pdf', bbox_inches='tight')
    plt.show()

def detections_And0p1(det_file, tenpercent_file):
    fraction_det = np.load(det_file)
    print(fraction_det.shape)
    tenpercent_det = np.load(tenpercent_file)
    print(tenpercent_det.shape)

    plt.figure(figsize=[5,4],dpi=300)
    colors = cm.get_cmap('viridis')(np.linspace(0, 1, 4))
    z_bins = [0,0.009,0.1,0.2,0.6]

    binwidth = 0.5
    bins = numpy.arange(5,11,binwidth)
    mid_bins = (bins[1:] + bins[:-1])*0.5
    print("mid bins shape", mid_bins.shape)

    for i in [1,2,0,3]: #range(len(z_bins)-1): 
        if i==0:
            label = 'D < 40 Mpc'
        elif i==1:
            label = 'D > 40 Mpc, z < 0.1'
        else:
            label=f'{z_bins[i]} < z < {z_bins[i+1]}'
        plt.bar(mid_bins, fraction_det[i], label=label, edgecolor=colors[i], width=binwidth, facecolor='None') #edgecolor=colors[i], linewidth=2)#, edgecolor=color[i], facecolor='None')
        plt.bar(mid_bins, tenpercent_det[i], edgecolor=colors[i], width=binwidth, facecolor='None')

    handles, labels = plt.gca().get_legend_handles_labels()

    order = []
    for i in range(len(z_bins) - 1):
        if i==0:
            label = 'D < 40 Mpc'
        elif i==1:
            label = 'D > 40 Mpc, z < 0.1'
        else:
            label=f'{z_bins[i]} < z < {z_bins[i+1]}'
        order.append(label)

    ordered_handles = [handles[labels.index(o)] for o in order]
    plt.legend(ordered_handles, order, loc='upper left')

    #plt.legend()
    #plt.title('Confused with galaxy with atleast 10% of MHI')
    plt.xlabel('log($M_{HI}/M_{\odot}$)')
    plt.ylabel('Fraction of detections in blends')
    plt.tight_layout()
    plt.savefig('blends_MHI_z_Mdet_True.png')
    plt.show()

def fracConfusion_MHI(radius=True):
    p_list = numpy.zeros(len(z_list))
    N_list = numpy.zeros(len(z_list))
    catalog_list = []
    blended_list = []

    for i in range(len(p_list)):
        sys.stdout.write('\r')
        sys.stdout.write(str(int((i+1)*100./float(len(p_list))))+'% complete')
        sys.stdout.flush()
        
        D = co_dist(z_list[i])
        
        D_beam = phys_size((beam/60.)*numpy.pi/180.,z_list[i])
        if radius:
            D_beam = D_beam/2 
        
        N_list[i] = (area/3.)*(co_dist(z_list[i]+z_step/2.)**3. - co_dist(z_list[i]-z_step/2.)**3.)*n_MHI_dist(co_dist(z_list[i]),z_list[i])
        p_list[i], _ = P_blend(D,z_list[i],D_beam,N_rands = 100000,den=False,RFI=False)

        min_mass = max(5,det_lim_gen(numpy.log10(25.),D,z_list[i]))
        max_mass = 12
        logMHI = numpy.linspace(min_mass, max_mass, 100000)
        himf = HIMF(logMHI)
        pdf = himf / numpy.sum(himf)
        catalog_list.append(numpy.random.choice(logMHI, size=int(N_list[i]), p=pdf))
        
        #logMHI = numpy.linspace(5, max_mass, 100000)
        logMHI = numpy.linspace(min_mass, max_mass, 100000)
        himf = HIMF(logMHI)
        pdf = himf / numpy.sum(himf)
        blended_list.append(numpy.random.choice(logMHI, size=int(N_list[i]*p_list[i]), p=pdf))

    with open("MJ_allsources_MHI_5year_z0to0p6_M0p1_True_radius.pkl", "wb") as f:
        pickle.dump(catalog_list, f)

    with open("MJ_blendedsources_MHI_5year_z0to0p6_M0p1_True_radius.pkl", "wb") as f:
        pickle.dump(blended_list, f)

def plot_Confusion_MHI(MHI_catfile, MHI_blendfile):
    with open(MHI_catfile, "rb") as f:
        MHI_catalog = pickle.load(f)
    with open(MHI_blendfile, "rb") as f:
        MHI_blended = pickle.load(f)

    plt.figure(figsize=[5,4],dpi=300)

    colors = cm.get_cmap('viridis')(np.linspace(0, 1, 4))
    z_bins = [0,0.009,0.1,0.3,0.6]

    binwidth = 0.3
    bins = numpy.arange(5,11,binwidth)
    mid_bins = (bins[1:] + bins[:-1])*0.5
    fraction_blends = np.zeros((len(z_bins), len(mid_bins)))

    for i in [1,2,0,3]: #range(len(z_bins)-1): 
        idx1 = numpy.argmin(numpy.abs(z_list - z_bins[i]))
        idx2 = numpy.argmin(numpy.abs(z_list - z_bins[i+1]))
        total = numpy.concatenate([numpy.array(x) for x in MHI_catalog[idx1:idx2]])
        blend = numpy.concatenate([numpy.array(x) for x in MHI_blended[idx1:idx2]])
        total_counts, bin_edges = numpy.histogram(total, bins=bins)
        print("total counts is ", total_counts)
        blended_counts, bin_edges = numpy.histogram(blend, bins=bins)
        print("blended counts is ", blended_counts)
        fraction_blended = blended_counts / total_counts
        if i==0:
            label = 'D < 40 Mpc'
        elif i==1:
            label = 'D > 40 Mpc, z < 0.1'
        else:
            label=f'{z_bins[i]} < z < {z_bins[i+1]}'
        plt.bar(mid_bins, fraction_blended, label=label, color=colors[i], width=0.5, alpha=0.2) #edgecolor=colors[i], linewidth=2)#, edgecolor=color[i], facecolor='None')
        fraction_blends[i] = fraction_blended
        #plt.set_ylim(0,0.4)

    handles, labels = plt.gca().get_legend_handles_labels()

    order = []
    for i in range(len(z_bins) - 1):
        if i==0:
            label = 'D < 40 Mpc'
        elif i==1:
            label = 'D > 40 Mpc, z < 0.1'
        else:
            label=f'{z_bins[i]} < z < {z_bins[i+1]}'
        order.append(label)

    ordered_handles = [handles[labels.index(o)] for o in order]
    plt.legend(ordered_handles, order, loc='upper left')

    #plt.legend()
    #plt.title('Confused with galaxy with atleast 10% of MHI')
    plt.xlabel('log($M_{HI}/M_{\odot}$)')
    plt.ylabel('Fraction of detections in blends')
    plt.tight_layout()
    plt.savefig('blends_MHI_z_Mdet_True_zwidths.png')
    plt.show()
    np.save('fractionBlends_Detection_radius.npy', fraction_blends)
    #np.save('fractionBlends_10pDetection_zwidths.npy', fraction_blends)


def Mint_confused(z,D_beam,N_rands=1000,m_min=5.,m_max=12.):

    w2_min = numpy.log10(25.)
    w2_max = 3
    #w2_max = numpy.log10((600))

    rands = numpy.random.uniform(
        0.,1.,(2,1,N_rands)
    )

    w2_vals = w2_min + (w2_max-w2_min)*rands[0]

    m_vals = m_min + (m_max-m_min)*rands[1]

    # w_tot = (
    #     10.**numpy.transpose(
    #         numpy.tile(w1_vals,(N_rands,1))
    #     ) + 10.**w2_vals
    # )
    w_tot = 300

    vals = numpy.sum((10.**m_vals)*HIMF(m_vals)*p_w_m(w2_vals,m_vals)*m_av_mod(w_tot/70.,D_beam/2,1.)*E(z)**2,axis=1)

    vol = (m_max-m_min)*(w2_max-w2_min)

    vals = vals*vol/float(N_rands)

    return vals

def Mint_confused2(D,z,m1_vals,w1_vals,D_beam,N_rands=1000,m_mintest=5, m_maxtest=12.0):
    '''Carries out an MC integration to find the expected number of sources in the cylindrical volume.'''
    
    w2_min = numpy.log10(25.)
    w2_max = 3.
    
    rands = numpy.random.uniform(0.,1.,(2,len(w1_vals),N_rands))
    
    w2_vals = w2_min + (w2_max-w2_min)*rands[0]
    
    m_min = m_mintest
    m_max = m_maxtest
    
    m_vals = m_min + (m_max-m_min)*rands[1]
    
    # sum of the spectra widths
    w_tot = 10.**numpy.transpose(numpy.tile(w1_vals,(N_rands,1))) + 10.**w2_vals
    # modifying by w_tot = wtot*(1+z) for observed widths rather than at-rest widths (changed by Akanksha):
    w_tot = (1+z)*w_tot

    Mvals = numpy.sum((10**m_vals)*HIMF(m_vals)*p_w_m(w2_vals,m_vals)*m_av_mod(w_tot/140.,D_beam/2,1.)*E(z)**2,axis=1)

    vol = (m_max-m_min)*(w2_max-w2_min)

    Mvals = Mvals*vol/float(N_rands)
    
    return Mvals

def P_confused(D,z,D_beam,N_rands=1000,
               m_mintest=5.0,m_maxtest=12.0):

    w1_min = numpy.log10(25.)
    w1_max = 3.

    rands = numpy.random.uniform(0.,1.,(2,N_rands))

    w1_vals = w1_min + (w1_max-w1_min)*rands[1]

    m_min = max(m_mintest,det_lim_gen(numpy.log10(25.),D,z))
    m_max = m_maxtest

    if m_min >= m_max:
        return 0.

    m1_vals = m_min + (m_max-m_min)*rands[0]

    # Inner MC: expected confused mass per primary
    M_vals = Mint_confused2(
        D,z,m1_vals,w1_vals,D_beam,
        int(N_rands/10),
        m_mintest=m_mintest,
        m_maxtest=m_maxtest
    )

    # Primary detection probability
    P_det = det_test_gen(m1_vals,w1_vals,D,z)

    # Primary population weights
    weights = (
        P_det
        * HIMF(m1_vals)
        * p_w_m(w1_vals,m1_vals)
    )

    # Integrate over primary population
    outer_vol = (m_max-m_min)*(w1_max-w1_min)

    numerator = numpy.sum(weights*M_vals)*outer_vol/N_rands

    denominator = n_MHI_dist(D,z)

    return numerator/denominator

def calc_Mstack(Nruns=1000):
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.6,z_step)
    #mass = [5,6,7,8,9,10,11]

    p_list = numpy.zeros(len(z_list))
    MHI_stack = numpy.zeros((len(z_list), Nruns))
    #Nvals_list = numpy.zeros((len(z_list), len(mass)))
    Nvals_list = numpy.zeros((len(z_list), Nruns))
    #Nvals_list = numpy.zeros(len(z_list))
    Mstack_Mlim = np.zeros((len(z_list),Nruns))
    Mstack_rewrite = np.zeros(len(z_list))
    M_lim = np.zeros(len(z_list))

    #for j in range(len(mass)):
    for i in range(len(p_list)):
        sys.stdout.write('\r')
        sys.stdout.write(str(int((i+1)*100./float(len(p_list))))+'% complete')
        sys.stdout.flush()
            
        D = co_dist(z_list[i])
        D_beam = phys_size((beam/60.)*numpy.pi/180.,z_list[i])
        M_lim[i] = det_lim_gen(w=np.log10(25.),D=D,z=z_list[i],f_b=1)
        Mstack_rewrite[i] = Mstack_Jones2016(z=z_list[i], beam=4, zevo=True)
        for j in range(Nruns):

            
            #if j<(len(mass)-1):
            #    p_list[i], Nvals_list[i,j] = P_blend(D,z_list[i],D_beam,N_rands=100000,den=False,RFI=False,m_mintest=mass[j], m_maxtest=mass[j+1])
            
            #else:
            #p_list[i], Nvals_list[i,j] = P_blend(D,z_list[i],D_beam,N_rands=100000,den=False,RFI=False,m_mintest=5.0, m_maxtest=12.0)
            #p_list[i], Nvals_list[i] = P_blend(D,z_list[i],D_beam,N_rands=1000,den=False,RFI=False)
            #print(Nall.shape)
            #Nvals_list[i] = np.mean(Nall)
            #print(Nvals_list[i])
            MHI_stack[i,j] = Mint_confused(z_list[i],D_beam,N_rands=100000,m_min=5.,m_max=12.)
            #MHI_stack[i] = P_confused(D,z_list[i],D_beam,1000,m_mintest=5.0, m_maxtest=12.0)
            Mstack_Mlim[i,j] = MHI_stack[i,j]/(10**M_lim[i])

            sys.stdout.write('\r')
            sys.stdout.write(str('100% complete'))
            sys.stdout.flush()
            print('\n')

    # logMHI = np.linspace(5, 12, 100000)
    # himf = HIMF(logMHI)
    # pdf = himf / np.sum(himf)
    # Sint_runs = np.zeros((len(z_list),Nruns))
    # 
    # M_min = np.zeros(len(z_list))

    # for j in range(Nruns):
    #     print(j)
    #     for i in range(len(z_list)):
    #         D = co_dist(z_list[i])
    #         M_min[i] = det_lim_gen(np.log(15.),D,z_list[i])
    #         #print(M_min)
    #         Sint_min = Sint(MHI=10**M_min[i], D=D, z=z_list[i])
    #         #print(Nvals_sum[i])
    #         # if Nvals_list[i,j] is np.nan:
    #         #     Nvals_list[i,j]=0
    #         MHIs = np.random.choice(logMHI, size=int(Nvals_list[i,j]), p=pdf)
    #         #MHIs = np.random.choice(logMHI, size=int(Nvals_list[i]), p=pdf)
    #         MHI_stack[i,j] = np.sum(10**MHIs)
    #         Sints = Sint(MHI=10**MHIs, D=D, z=z_list[i])
    #         Sint_runs[i,j] = np.sum(Sints) / Sint_min
    #         Mstack_Mlim[i,j] = MHI_stack[i,j] / (10**M_min[i])

    # np.save('Mstack_Jones.npy', np.asarray([np.mean(MHI_stack, axis=1), z_list]))
    #np.save('Sint_rerun.npy', Sint_runs)
    #np.save('Mstack_Mlim.npy', Mstack_Mlim)
    #np.save('Mlim.npy', M_min)
    #print(MHI_stack)
    #MJ_Mstack = np.load('/Users/akankshabij/Documents/PhD/Scripts/stacking_OG/HI_stack_confusion/code/Mstack_Jones.npy')
    plt.figure(figsize=[5,4], dpi=200)
    plt.plot(z_list, np.mean(MHI_stack, axis=1), label='MJones 2015 - updated')
    #plt.plot(MJ_Mstack[0], MJ_Mstack[1], label='MJones 2016')
    plt.plot(z_list, Mstack_rewrite, label='Redshift evolution')
    plt.legend()
    plt.xlabel('Redshift z')
    plt.ylabel('M_stack')
    #plt.plot(z_list, np.mean(Sint_runs, axis=1), color='black')
    #plt.plot(z_list, np.mean(Mstack_Mlim, axis=1), color='blue')
    plt.yscale('log')
    plt.show()

    mean = np.mean(Mstack_Mlim, axis=1)
    error = np.std(Mstack_Mlim, axis=1)
    #print(error)
    plt.figure(figsize=[5,4], dpi=200)
    plt.plot(z_list, np.mean(Mstack_Mlim, axis=1))#, label='MJones 2015 - updated')
    #plt.plot(MJ_Mstack[0], MJ_Mstack[1], label='MJones 2016')
    #plt.plot(z_list, Mstack_rewrite/(10**M_lim), label='Redshift evolution')
    plt.legend()
    plt.xlabel('Redshift z')
    plt.ylabel('M_stack/M_lim')
    #plt.fill_between(z_list, mean-error, mean+error, alpha=0.3, color='gray')
    #plt.plot(z_list, np.mean(Sint_runs, axis=1), color='black')
    #plt.plot(z_list, np.mean(Mstack_Mlim, axis=1), color='blue')
    plt.show()

    np.save("Mstack_Mlim_avg.npy", Mstack_Mlim)
    # np.save("Mstack_Mlim_relation.npy", Mstack/req)

    # plt.figure()
    # plt.plot(z_list, np.mean(Mstack_Mlim, axis=1))
    # plt.fill_between(z_list, mean-error, mean+error, alpha=0.3, color='gray')
    # plt.show()

def plot_Hist_avg():
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.6,z_step)
    idx = int(numpy.argmin(numpy.abs(z_list - 0.1)))
    print("z is ", z_list[idx])

    Mstack_Mlim = np.load('Mstack_Mlim.npy')
    
    #Sint_runs = np.load('Sint_1000runs_allz.npy')[0:360,:]
    MJ_Mstack = np.load('../HI_stack_confusion/code/Fraction_MHI_redo.npy')
    plt.figure()
    plt.hist(Mstack_Mlim[idx], bins=100, alpha=0.5)
    plt.axvline(np.mean(Mstack_Mlim[idx]), color='black', linestyle='--', label='Mean 1000 trials')
    plt.axvline(np.median(Mstack_Mlim[idx]), color='red', linestyle='--', label='Median 1000 trials')
    plt.axvline(MJ_Mstack[1,idx], color='green', linestyle='--', label='MJones stack')
    #plt.hist(Sint_runs[idx], bins=100, alpha=0.5)
    #plt.axvline(np.mean(Sint_runs[idx]), color='green', linestyle='--', label='Mean')
    #plt.axvline(np.median(Sint_runs[idx]), color='red', linestyle='--', label='Median')M
    plt.xlabel('Mstack/Mlim')
    #plt.yscale('log')
    plt.title('Distribution of 1000 trails at z=0.1')
    plt.legend()
    plt.show()
    print(Mstack_Mlim.shape)
    print(z_list.shape)

def plot_MikeStack_Comparison():
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.6,z_step)

    Mstack_Mlim = np.load('Mstack_Mlim_Navg.npy')
    mean = np.mean(Mstack_Mlim, axis=1)
    error = np.std(Mstack_Mlim, axis=1)
    #MJ_Mstack = np.load('../HI_stack_confusion/code/Fraction_MHI_redo.npy')
    #Mstack_Mlim = np.load('Sint_1000runs_allz.npy')[0:360,:]
    MJ_Mstack = np.load('../HI_stack_confusion/code/Fraction_MHI_redo.npy')
    fig,ax = plt.subplots(figsize=[10,8])
    plt.plot(MJ_Mstack[0], MJ_Mstack[1], label='MJones stacking code')
    plt.plot(z_list, np.mean(Mstack_Mlim, axis=1), label='1000 draws mean')
    ax.fill_between(z_list, mean-error, mean+error, alpha=0.3, color='gray')
    plt.ylim(0,1)
    #plt.plot(z_list, np.median(Mstack_Mlim, axis=1), label='1000 draws median')
    plt.xlabel('z')
    plt.ylabel('Mstack/Mlim')
    plt.legend()
    plt.show()

def compare_detectionLimit():
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.6,z_step)
    MHI_lim = np.zeros(len(z_list))
    MHI_limMod = np.zeros(len(z_list))
    MHI_lim_bij = np.zeros(len(z_list))
    #MHI_stack2 = np.zeros(len(z_list))
    #stack = np.load('/Users/akankshabij/Documents/PhD/Scripts/HI_stack_confusion/code/M_lim_stack.npy')
    #z_stack = stack[0]; MHI_stack = stack[1]

    for i in np.arange(len(z_list)):
        D = co_dist(z_list[i])
        DL = gf.Luminosity_Dist(z_list[i])
        MHI_lim[i] = det_lim_gen_Jones(w=np.log10(25.),D=DL,z=z_list[i],f_b=1)
        MHI_limMod[i] = det_lim_gen_JonesModified(w=np.log10(25.),D=DL,z=z_list[i],f_b=1)
        MHI_lim_bij[i] = det_lim_gen(np.log10(25.),D,z_list[i],f_b=1)
        #MHI_stack2[i] = genfun.det_lim_gen(w=np.log10(25.),D=D,z=z_list[i],f_b=1)

    plt.figure(figsize=[4,3], dpi=200)
    plt.plot(z_list, MHI_lim, label='MJones detection limit')
    plt.plot(z_list, MHI_limMod, label='MJones detection limit - modified')
    plt.plot(z_list, MHI_lim_bij, label='Meyers detection limit', linestyle='--')
    plt.xlabel('Redshift z')
    plt.ylabel('Detection limit M_lim ($M_{\odot}$)')
    #plt.plot(z_stack, MHI_stack, label='stackCode')
    #plt.plot(z_list, MHI_stack2, label='stackCode', linestyle='--')
    plt.grid(True)
    plt.legend()
    plt.show()

def compare_comovingD():
    z = np.arange(0,1,1e-3)
    DC1 = cosmo.comoving_distance(z).to_value(u.Mpc)
    DC2 = np.zeros(z.shape[0])
    for i in np.arange(len(z)):
        DC2[i] = co_dist(z[i])
    plt.figure()
    plt.plot(z, DC1)
    plt.plot(z, DC2, linestyle='--')
    plt.show()

def compare_H0_Hz():
    z_step = 500./300000.
    zstart=z_step/2
    z_list = numpy.arange(zstart,0.6,z_step)

    p_H0 = np.load('fracz_M0p1_z0p6_zstep500_radius_zevo_H0.npy')
    p_Hz = np.load('fracz_M0p1_z0p6_zstep500_radius_zevo_Hz.npy')

    plt.figure()
    plt.plot(z_list, p_H0, label='with H0')
    plt.plot(z_list, p_Hz, label='with Hz')
    plt.legend()
    plt.show()

def phi_confusion():
    bins = np.arange(4.9, 12.2, 0.1)
    print("bins are ", bins)
    stats_HIMF = np.load('/Users/akankshabij/Documents/PhD/CANFAR/phi_counts.npy')
    stats_confused = np.load('/Users/akankshabij/Documents/PhD/CANFAR/phi_counts_confusion.npy')
    #stats_confused = np.load('/Users/akankshabij/Documents/PhD/CANFAR/phi_counts_confusion_SNR10.npy')

    phi_true = np.array(stats_HIMF[0])     
    counts_true = np.asarray(stats_HIMF[1])
    phi_conf = np.array(stats_confused[0])
    counts_conf = np.array(stats_confused[1])

    bad = np.median(counts_true, axis=0) < 10            # shape (n_bins,)
    phi_true[:, bad] = np.nan
    remove0 = counts_conf==0
    counts_conf[remove0]=np.nan
    bad_conf = np.nanmedian(counts_conf, axis=0) < 10
    phi_conf[:, bad_conf] = np.nan
    remove0 = phi_conf==0
    phi_conf[remove0]=np.nan

    counts_mean = np.nanmean(counts_true, axis=0)
    counts_std = np.nanstd(counts_true, axis=0)
    phi_16, phi_med, phi_84 = np.nanpercentile(phi_true, [16, 50, 84], axis=0)
    conf_16, conf_med, conf_84 = np.nanpercentile(phi_conf, [16, 50, 84], axis=0)
    conf_mean = np.nanmean(phi_conf, axis=0)
    counts_conf_mean = np.nanmean(counts_conf, axis=0)
    counts_conf_std = np.nanstd(counts_conf, axis=0)

    mid_bins = 0.5*(bins[1:] + bins[:-1])
    print("mid_bins are ", mid_bins)
    JonesHIMF = HIMF_Jones2018(MHI=MHI_grid)

    print("shape is ", phi_conf.shape)
    print("mid bins ", mid_bins.shape)

    fig, axs = plt.subplots(2, 1, figsize=(5.5, 7.3), dpi=300, sharex=True)#, gridspec_kw={'height_ratios': [1, 1, 0.4]})
    plt.subplots_adjust(hspace=0)
    axs[0].fill_between(mid_bins, phi_16, phi_84, alpha=0.3, color='gray')
    axs[0].scatter(mid_bins, phi_med, s=4, color='black', label='without confusion')
    axs[0].plot(np.log10(MHI_grid), JonesHIMF, label='Jones+2018', color='gray', linewidth=1, linestyle='--')
    axs[0].errorbar(mid_bins, conf_med, yerr=[conf_med - conf_16, conf_84 - conf_med],
                    fmt='.', color='red', ecolor='gray', capsize=3,label='median with confusion')
    axs[0].set_yscale('log')
    axs[0].set_xlim(10,11)
    axs[0].set_ylim(10**(-7.5), 10**(-2.5))
    axs[0].legend()

    axs[1].stairs(counts_mean, bins, color='black', label='without confusion')
    axs[1].stairs(counts_mean + counts_std, bins, baseline=np.clip(counts_mean - counts_std, 0.1, None),
              fill=True, color='gray', alpha=0.3)
    axs[1].errorbar(mid_bins, counts_conf_mean, yerr=counts_conf_std, fmt='.', color='red', ecolor='gray', capsize=3,
                label='with confusion')
    axs[1].set_yscale('log')
    axs[1].set_xlim(10,11)
    axs[1].legend()
    axs[0].set_ylabel('$\phi(M_{HI})h_{70}^{-3}$[Mpc$^{-3}$ dex$^{-1}$]')
    axs[1].set_ylabel('Counts')
    axs[1].set_xlabel('log($M_{HI}h^{2}_{70}/M_{\odot}$)')
    plt.savefig('HIMF_confusion.pdf')

def plot_Mlim_Mstack():
    Mstack_Jones = np.load('../../stacking_OG/HI_stack_confusion/code/Mstack_Jones.npy')
    z = Mstack_Jones[0] ; Mstack = Mstack_Jones[1]
    obs_yrs = [1,2,3,5]
    RMS = []
    MHI_lims = []
    plt.figure(figsize=[5,3], dpi=200)
    plt.plot(z, Mstack, label='Mstack', color='black', linestyle='--')
    upchan_res = width_vel2freq(5)
    print("upchan res", upchan_res)
    
    for yr in obs_yrs:
        _, RMS_mJy, _ = build_survey(switch_int=7, obs_years=yr, z=z, start=20, end=80)
        RMS.append(RMS_mJy)
        MHI_lim = estimate_MHImax(z=z, sigma=6, RMS_chan=RMS_mJy,  DeltaV=25, chan_width=upchan_res)
        MHI_lims.append(MHI_lim)
        rms = RMS_mJy[0]
        plt.plot(z, MHI_lim, label=f'MHI detection limit for {yr}-year survey, RMS={rms:.2f} mJy for 5 km/s')
        plt.yscale('log')
        plt.xlabel('Redshift z')
        plt.ylabel('MHI (M$_{\odot}$)')
    plt.legend()
    plt.show()

    plt.figure(figsize=[5,3], dpi=200)
    for i in np.arange(len(obs_yrs)):
        Mstack_Mlim = Mstack / MHI_lims[i]
        plt.plot(z, Mstack_Mlim, label=f'MHI detection limit for {obs_yrs[i]}-year survey, RMS={RMS[i][0]:.2f} mJy for 5 km/s')
    plt.legend()
    plt.show()
    
phi_confusion()
#compare_detectionLimit()
#plot_fracz_combined()
#fracConfusion_z()
#compare_H0_Hz()
#plot_fracz_combined()
#calc_Mstack(Nruns=1)
#plot_Mlim_Mstack()
#calc_Mstack()
#plot_MikeStack_Comparison()
#plot_Hist_avg()
#
#compare_confusion_zwidths()
#plot_fracz_combined()
#fracConfusion_z()
#compare_comovingD()
#detections_And0p1(det_file='fractionBlends_Detection.npy', tenpercent_file='fractionBlends_10pDetection.npy')
#fracConfusion_MHI()
#plot_Confusion_MHI(MHI_catfile='MJ_allsources_MHI_5year_z0to0p6_Mdet_True_radius.pkl', 
#                    MHI_blendfile='MJ_blendedsources_MHI_5year_z0to0p6_Mdet_True_radius.pkl')
# plot_Confusion_MHI(MHI_catfile='MJ_allsources_MHI_5year_z0to0p6_M0p1_True_radius.pkl', 
#                     MHI_blendfile='MJ_blendedsources_MHI_5year_z0to0p6_M0p1_True_radius.pkl')