import numpy as np
from Confused_spectra import *
from Generate_Catalog import *
from Galaxy_Functions import *
import matplotlib.pyplot as plt 
from CHORD_Sensitivity import *
from Gaussian_Estimate import *
from Plotting import *
import sys
import signal
from Generate_Spectra import *
from mpi4py import MPI
from astropy.cosmology import z_at_value
from scipy.optimize import brentq
from scipy.stats import binned_statistic

# def calculate_zmax(z, SNR_sigma):

#     DL_obs = cosmo.luminosity_distance(z).value

#     target = (
#         DL_obs**2 / (1 + z)
#         * SNR_sigma
#     )

#     def func(ztrial):
#         DL_trial = cosmo.luminosity_distance(ztrial).value

#         return DL_trial**2 / (1 + ztrial) - target

#     zmax = brentq(func, z, 10.0)

#     return zmax

#def Vmax_corr(SNR, z, sigma, solidang, W50, S21, S21lim, Dmax, zsurvey=None, zmin=None):
def Vmax_corr(SNR, z, sigma, solidang, zsurvey=None, zmin=None):
    DC = cosmo.comoving_distance(z).to_value(u.Mpc)
    DL = cosmo.luminosity_distance(z).to_value(u.Mpc)
    
    if zsurvey is None:
        DC_survey = np.max(DC)
    else:
        DC_survey = cosmo.comoving_distance(zsurvey).to_value(u.Mpc)
    if zmin is None:
        DC_min = np.min(DC)
    else:
        DC_min = cosmo.comoving_distance(zmin).to_value(u.Mpc)

    #DL_max = Dmax
    DL_max = DL*np.sqrt(SNR/sigma)
    #DL_max = DL*np.sqrt(S21/S21lim)
    #print("S21/S21lim", S21/S21lim)
    #print("SNR/sigma", (SNR/sigma))
    #DL_max = DL*np.sqrt((SNR/sigma)*np.sqrt(W50/25)) 
    zinterp = build_z_interp_DL()
    zmax = zinterp(DL_max)
    #zmax = calculate_zmax(z, SNR/sigma)
    #zmax = np.array([calculate_zmax(zi, SNRi/sigma) for zi, SNRi in zip(z, SNR)])
    DC_max = cosmo.comoving_distance(zmax).to_value(u.Mpc)

    #Dmax_comov = DC_max
    Dmax_comov = np.minimum(DC_max, DC_survey)
    #print("Dmax_comov ", Dmax_comov)
    #print("DC_min", DC_min)
    Vmax = VolumeFromDist(Dmax_comov, solidang=solidang, Dmin=DC_min)
    #Vmax = (solidang / 3) * (Dmax_comov**3 - DC**3)
    #print("does this occur? ", np.where(DC_min > DC_max))
    #Vmax = (solidang / 3) * ((Dmax_comov-DC_min)**3)

    return Vmax

def MonteCarlo_HIMF(zmax=0.1, dec1=20, dec2=80, trials=1000, zmin=0, sigma=6, obs_year=5, Spectra=False):
    upchan_res = width_vel2freq(del_Vrest=5)
    #RMS_mJy = time2RMS(days=5*365/24, decl=np.deg2rad(20), nu=upchan_res*u.Hz).value
    solidang = solid_angle(dec1=dec1, dec2=dec2, ra1=0, ra2=360)
    print("solidang is ", solidang)
    bins = np.arange(4.9, 12.2, 0.2)
    binwidth = (bins[1:])-(bins[:-1])
    bin_centers = mid_bin(bins)

    z_step = 0.008
    z_bins = np.arange(-1*z_step/2, zmax+z_step, z_step)
    
    phi = np.zeros((trials, len(bins)-1))
    Counts = np.zeros((trials, len(bins)-1))
    z_Counts = np.zeros((trials, len(z_bins)-1))

    for i in np.arange(trials):
        print(i)
        # if exit_now:
        #     print("Saving checkpoint before timeout...")
        #     np.save('catalogs_output/phi_counts_z0p8_1yr_1000_until{i}.npy',
        #             np.asarray([phi, Counts]))
        #     np.save('catalogs_output/counts_z0p8_1yr_1000_unit{i}.npy',
        #             z_Counts)
        #     print("Done. Exiting.")
        #     sys.exit(0)

        alpha, M_s, phi_s = choose_SchechParams()
        HIMF = schechter_fit_lg(MHI_grid, phi_s=phi_s, M_s=M_s, alpha=alpha)
        # plt.figure()
        # plt.plot(np.log10(MHI_grid), np.log10(HIMF))
        #plt.plot(np.log10(MHI_grid), np.log10(HIMF_Jones2018(MHI=MHI_grid)), label='HIMF - drawn from, Jones2018')
        catalog = Gen_Catalog(zmax=zmax, dec1=dec1, dec2=dec2, zmin=zmin, save=False, 
                              phi_s=phi_s, alpha=alpha, M_s=M_s, Fluxlim=True, obs_year=obs_year)
        # cat2 = Gen_Catalog(zmax=1, dec1=dec1, dec2=dec2, zmin=0.3, save=False, 
        #                       phi_s=phi_s, alpha=alpha, M_s=M_s, Fluxlim=True, obs_year=obs_year)
        # print("cat 1 shape is ", cat1.shape)
        # print("cat 2 shape is ", cat2.shape)
        # catalog = np.concatenate((cat1, cat2), axis=1)
        print("catalog shape is ", catalog.shape)
        MHI = catalog[0]
        W50 = catalog[3]
        D = catalog[6]
        z = catalog[8]
        W50_broad = W50_broadened(W50)
        dec = catalog[5]
        #print("max dec is ", np.max(dec))
        #print("min dec is ", np.min(dec))
        #RMS_mJy = RMS_fromDays(days=5*365/24, decl=np.deg2rad(20), z=z, nu=upchan_res*u.Hz).value
        #print("RMS values are", RMS_mJy)
        _, RMS_mJy, _ = build_survey(switch_int=7, obs_years=obs_year, z=z, start=dec1, end=dec2)
        SNR = SNR_int(z, MHI, W50_broad, RMS_mJy*1e-3, chan_width=upchan_res)
        SNR_spectra = SNR.copy()
        mask = SNR > 6
        print("number of detections without spectra", catalog[:,mask].shape[1])
        mask = (SNR > 6) #& (SNR < 8)
        print("number of detections to generate spectra", catalog[:,mask].shape[1])
        #np.save('detected_test.npy', catalog[:,mask])
        for j in range(SNR.shape[0]):
            if (SNR[j] > 6): #and SNR[j] < 8:
                #print("prevSNR is ", SNR[i])
                SNR_ = Generate_Spectra(size=1, MHI=np.asarray([MHI[j]]), W50=np.asarray([W50[j]]), 
                               D_C=np.asarray([D[j]]), z=np.asarray([z[j]]), RMS=np.asarray([RMS_mJy[j]]),
                                 prevSNR=np.asarray([SNR[j]]), plotSpectra=False)[0]
                #SNR_ = Spectra_SNRint(catalog=catalog[:,i], RMS=RMS_mJy[i], prevSNR=SNR[i])
                #print("factor difference", SNR[i]/SNR_)
                if SNR_==0:
                    print("0 SNR prev was ", SNR[j])
                if SNR_ < 6:
                    SNR_spectra[j] = SNR_
        mask = SNR_spectra > 6
        print("number of detections with spectra: ", catalog[:,mask].shape[1])
        Vmax = Vmax_corr(MHI[mask], z[mask], RMS_mJy[mask], W50_broad[mask], 
                         chan_width=upchan_res, sigma=sigma, solidang=solidang, zmin=zmin, zmax=zmax)
        counts_Vcorr, _ = np.histogram(np.log10(MHI[mask]), bins=bins, weights=1/Vmax)
        phi[i] = counts_Vcorr/binwidth
        counts, _ = np.histogram(np.log10(MHI[mask]), bins=bins)
        Counts[i] = counts
        z_Counts[i], _ = np.histogram(z[mask], bins=z_bins)

        np.save(f'catalogs_output/1run_phi_counts_checkpoint_wspectra_{obs_year}yr_z{zmax}_{i}.npy', np.asarray([phi, Counts]))
        np.save(f'catalogs_output/1run_z_counts_checkpoint_wspectra_{obs_year}yr_z{zmax}_{i}.npy', z_Counts)

        if i % 10 == 0:
            np.save(f'catalogs_output/phi_counts_checkpoint_wspectra_{obs_year}yr_z{zmax}_{i}.npy', np.asarray([phi, Counts]))
            np.save(f'catalogs_output/z_counts_checkpoint_wspectra_{obs_year}yr_z{zmax}_{i}.npy', z_Counts)
        #print("Counts is ", Counts[i])
        # plt.scatter(bin_centers, np.log10(phi[i]))
        # plt.savefig('Plots/trial1_phicounts.png')
        # plt.figure()
        # plt.plot(mid_bin(z_bins), z_Counts[i])
        # plt.yscale('log')
        # plt.savefig('Plots/trial1_counts_z.png')
        #recover_HIMF(catalog_fl='detected_test.npy', Vollim=False, RMS=RMS_mJy, sigma=6, bins=bins, figname='Plots/test_detections.png')
    #plt.savefig('Plots/HIMF_trials3.png')
    
    #np.save('catalogs_output/phi_counts_z0p8_1yr_1000.npy', np.asarray([phi, Counts]))
    #np.save('catalogs_output/counts_z0p8_1yr_1000.npy', z_Counts)
    #arr = np.load('catalogs_output/phi_counts.npy')
    #print(arr.shape)
    
def MonteCarlo_HIMF_parallel(zmax=0.1, dec1=20, dec2=80, trials=1000, zmin=0, sigma=6, sigma_cut=6, FluxCut=1,
                             obs_year=5, Spectra=False, Plot=False, chooseHIMF=True, save=True, 
                             minW50=24, confusion=False, confusionCorrect=True):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    start = time.time()

    upchan_res = width_vel2freq(del_Vrest=5)
    solidang = solid_angle(dec1=dec1, dec2=dec2, ra1=0, ra2=360)
    #print("solidang is ", solidang)
    bins = np.arange(4.9, 12.2, 0.1)
    #bins = np.arange(4.9, 12.2, 0.07)
    binwidth = (bins[1:])-(bins[:-1])
    bin_centers = mid_bin(bins)

    z_step = 0.01
    z_bins = np.arange(-1*z_step/2, zmax+z_step, z_step)
    
    if rank == 0:
        phi = np.zeros((trials, len(bins) - 1))
        phi_confusion = np.zeros((trials, len(bins) - 1))
        Counts = np.zeros((trials, len(bins) - 1))
        Counts_confusion = np.zeros((trials, len(bins) - 1))
        z_Counts = np.zeros((trials, len(z_bins) - 1))
        Merr_save = []
        z_save = []
    else:
        phi = None
        phi_confusion = None
        Counts = None
        Counts_confusion = None
        z_Counts = None
        Merr_save = None
        z_save = None

    for i in np.arange(trials):   
        if rank==0:
            print(f"Trial {i}", flush=True)
            alpha, M_s, phi_s = choose_SchechParams(choose=chooseHIMF)
        else:
            alpha = None
            M_s = None
            phi_s = None

        alpha, M_s, phi_s = comm.bcast((alpha, M_s, phi_s),root=0)

        seed_sequence = np.random.SeedSequence([12345, int(i), rank])
        rank_seed = seed_sequence.generate_state(1)[0]
        np.random.seed(rank_seed)

        catalog = Gen_Catalog(zmax=zmax, dec1=dec1, dec2=dec2, zmin=zmin, save=False, 
                            phi_s=phi_s, alpha=alpha, M_s=M_s, FluxCut=FluxCut, obs_year=obs_year, 
                            comm=comm, gather=False, minW50=minW50, sigma_int=sigma)
        # cutoff catalog
        
        MHI = catalog[0] ; W50 = catalog[3] ; D = catalog[6] ; z = catalog[8] ; ra = catalog[4] ; dec = catalog[5]  
        W50_broad = W50_broadened(W50)
        dec = catalog[5]
        _, RMS_mJy, _ = build_survey(switch_int=7, obs_years=obs_year, z=z, start=dec1, end=dec2)
        #print("RMS_mJy is ", RMS_mJy)
        RMS_Jy = RMS_mJy * 1e-3
        SNR = SNR_int(z, MHI, W50_broad, RMS_Jy, chan_width=upchan_res)
        #SNR = SNR_int(z, MHI, minW50, RMS_Jy, chan_width=upchan_res)
        #S21_int = MHI_to_Sint_freq(MHI, z)
        S21_int2 = S21_lim_Vel(SNR, RMS_Jy, upchan_res, W50_broad, z)
        #print("S21 int is ", S21_int)
        #print("S21_2 int is ", S21_int2)
        mask = SNR > sigma
        candidate_indices = np.where(SNR > sigma)[0] 
        SNR_spectra = SNR.copy()
        Sint_spectra = S21_int2.copy()
        MHI_confusion = MHI.copy()
        SNR_confusion = SNR_spectra.copy()
        MHI_error = np.zeros(MHI.shape[0])

        if Spectra: 
            if rank==0:
                print("number of detections to generate spectra/rank", catalog[:,mask].shape[1], flush=True)
            for j in candidate_indices:
                f_cen = f21_Hz / (1+z[j]) # Hz
                f_pad = width_vel2freq(1000) 
                f_axis = np.arange(f_cen-f_pad, f_cen+f_pad, width_vel2freq(5)) # hz
                SNR_spectra[j], f, Sf, Sint_spectra[j] = Generate_Spectra(MHI=MHI[j], W50=W50[j], z=z[j], RMS_Jy=RMS_Jy[j], faxis=f_axis)
                SNR_confusion[j] = SNR_spectra[j]
                if SNR_spectra[j]==0:
                    print("0 SNR prev was ", SNR[j], flush=True)
                if (SNR_spectra[j] > sigma) & confusion:
                    #plt.figure()
                    #plt.plot(f, Sf, label='Detection', color='black', linestyle='-')
                    _, Sfarr = combined_spectra(MHI[j], W50_broad[j], z[j], ra[j], dec[j], RMS_Jy[j], faxis=f_axis, trails=1)
                    Sf_stack = np.asarray(Sfarr)
                    if Sf_stack.shape[0] != 0:
                        #print("Sf_stack shape", Sf_stack.shape)
                        #print("f shape", f.shape)
                        stack_sum = np.sum(Sf_stack, axis=0)
                        MHI_stackspectra = get_MHI_freq(f, stack_sum, z=z[j])
                        #print("Mstack draw is ", np.log10(MHI_stackspectra))
                        Mstack_avg = Mstack_Jones2016(z[j], beam=4, zevo=False)
                        #print("Mstack avg is ", np.log10(Mstack_avg))
                        final_spectra = Sf + stack_sum
                        #print("final_spectra shape", final_spectra.shape)
                        #print("f shape", f.shape)
                        SNR_confusion[j], _ = SNRint(f, final_spectra, z[j], W50[j], MHI[j], RMS_Jy[j], check=False)
                        MHI_confusion[j] = get_MHI_freq(f, final_spectra, z=z[j])
                        MHI_error[j] = (MHI_confusion[j]-MHI[j])/MHI[j]
                        #print("MHI confusion", np.log10(MHI_confusion[j]))
                        #print("MHI ", np.log10(MHI[j]))
                        #print("Error is ", np.abs((MHI_confusion[j])-MHI[j])/MHI[j])
                        #print("SNR before confusion", SNR_spectra[j])
                        #print("SNR after confusion", SNR_confusion[j])
                        # if confusionCorrect:
                        #     Mstack_avg = Mstack_Jones2016(z[j], beam=4, zevo=False)
                        #     print("Mstack avg is ", np.log10(Mstack_avg))
                        #     print("Mconfusion is ", np.log10(MHI_confusion[j]))
                        #     if (MHI_confusion[j] > Mstack_avg):
                        #         MHI_confusion[j] = MHI_confusion[j] - Mstack_avg
                        #SNR_confusion[j] = 
                        #print("Final SNR is ", finalSNR)
                        #print("first SNR was ", SNR_spectra[j])
                        #print("Final MHI is ", np.log10(finalMHI))
                        #print("First MHI is ", np.log10(MHI[j]))
                    #     for k in np.arange(len(Sfarr)):
                    #        plt.plot(f, Sfarr[k])
                    #     plt.plot(f, stack_sum, label='Sum of Confused Sources', color='blue', linestyle=':')
                    #     plt.plot(f, stack_sum+Sf, label='Detection + Confusion', color='black', linestyle='--')
                    #     plt.title(f'log(MHI)={np.log10(MHI[j]):.2f}, MHI_conf={np.log10(MHI_confusion[j]):.2f}, z={z[j]:.1f}, D={D[j]:.0f} Mpc')
                    #     plt.xlabel('Frequency (Hz)')
                    #     plt.ylabel('Flux Density (Jy)')
                    # plt.legend()
                    # plt.show()

                # print("spectra SNR is ", SNR_spectra[j])
                # print("W50 SNR was", SNR[j])
                # print("SNR ratio ", SNR[j]/SNR_spectra[j])

        mask_spectra = (SNR_spectra > sigma_cut) 
        mask = (SNR_confusion > sigma_cut) 
        print("number of detections with spectra", catalog[:,mask].shape[1], flush=True)
        if save:
            np.save("5yr_z0p3to0p6_SpectraSNR_catalog.npy", np.asarray([MHI, D, z, SNR_spectra]))
        #S21_lim = S21_lim_Vel(SNR_spectra[mask], RMS_Jy[mask], upchan_res, 5, z[mask])
        #S21_lim = S21_lim_Vel(sigma, RMS_Jy[mask], upchan_res, 25, z[mask])
        #DL_max = estimate_DLmax(MHI[mask], z[mask], sigma, RMS_chan=RMS_mJy[mask], DeltaV=W50_broad[mask], chan_width=upchan_res)
        #print("S21_lim is ", S21_lim)
        #print("upchan res is ", upchan_res)

        Vmax = Vmax_corr(SNR_spectra[mask_spectra], z[mask_spectra], sigma_cut, solidang, zsurvey=zmax, zmin=zmin)
        Vmax_confusion = Vmax_corr(SNR_confusion[mask], z[mask], sigma_cut, solidang, zsurvey=zmax, zmin=zmin)
        #print("z min detection", np.min(z[mask]))

        #mask2 = z > 0.05
        #local_phi, _ = np.histogram(np.log10(MHI[mask][mask2]), bins=bins, weights=1/Vmax[mask2]) 
        local_phi, _ = np.histogram(np.log10(MHI[mask_spectra]), bins=bins, weights=1/Vmax)
        local_phiConfusion, _ = np.histogram(np.log10(MHI_confusion[mask]), bins=bins, weights=1/Vmax_confusion)
        local_Counts, _ = np.histogram(np.log10(MHI[mask_spectra]), bins=bins)
        local_Counts_conf, _ = np.histogram(np.log10(MHI_confusion[mask]), bins=bins)
        local_zCounts, _ = np.histogram(z[mask], bins=z_bins)

        global_phi_sum = comm.reduce(local_phi,op=MPI.SUM,root=0)
        global_phiConfusion = comm.reduce(local_phiConfusion,op=MPI.SUM,root=0)
        global_counts = comm.reduce(local_Counts,op=MPI.SUM,root=0)
        global_counts_conf = comm.reduce(local_Counts_conf,op=MPI.SUM,root=0)
        global_z_counts = comm.reduce(local_zCounts,op=MPI.SUM,root=0)
        if confusion:
            Merr_list = comm.gather(MHI_error[mask], root=0)
            z_list = comm.gather(z[mask], root=0)

        if rank==0:
            phi[i] = global_phi_sum / binwidth
            phi_confusion[i] = global_phiConfusion / binwidth
            Counts[i] = global_counts
            Counts_confusion[i] = global_counts_conf 
            z_Counts[i] = global_z_counts
            if confusion:
                #global_Merr = np.concatenate(Merr_list)
                #global_z = np.concatenate(z_list)
                Merr_save.append(np.concatenate(Merr_list))
                z_save.append(np.concatenate(z_list))

            #if i % 100 == 0:
            #    np.save(f'catalogs_output/Convert_phi_counts_checkpoint_wspectra_{obs_year}yr_z{zmax}_{i}.npy', np.asarray([phi, Counts]))
            #    np.save(f'catalogs_output/Convert_z_counts_checkpoint_wspectra_{obs_year}yr_z{zmax}_{i}.npy', z_Counts)

            if Plot:
                plt.close('all')
                #plt.figure()
                #Vsurvey = VolumeFromDist(cosmo.comoving_distance(zmax).to_value(u.Mpc), solidang=solidang, Dmin=cosmo.comoving_distance(zmin).to_value(u.Mpc))
                #f = Vmax / Vsurvey
                #plt.scatter(np.log10(MHI[mask]), f)
                #plt.scatter(np.log10(MHI[mask]), Vmax)
                #plt.show()

                if confusion:
                    print("plotting and saving")
                    global_Merr = np.concatenate(Merr_save)
                    global_z = np.concatenate(z_save)

                    mean, edges, _ = binned_statistic(global_z, global_Merr, statistic='mean', bins=z_bins)
                    median, _, _ = binned_statistic(global_z, global_Merr, statistic='median', bins=z_bins)
                    std, _, _ = binned_statistic(global_z, global_Merr, statistic='std', bins=z_bins)
                    count, _, _ = binned_statistic(global_z, global_Merr, statistic='count', bins=z_bins)
                    p5, _, _ = binned_statistic(global_z, global_Merr, bins=z_bins,
                                statistic=lambda v: np.percentile(v, 5) if len(v) else np.nan)
                    p16, _, _ = binned_statistic(global_z, global_Merr, bins=z_bins,
                                statistic=lambda v: np.percentile(v, 16) if len(v) else np.nan)
                    p84, _, _ = binned_statistic(global_z, global_Merr, bins=z_bins,
                                statistic=lambda v: np.percentile(v, 84) if len(v) else np.nan)
                    p95, _, _ = binned_statistic(global_z, global_Merr, bins=z_bins,
                                statistic=lambda v: np.percentile(v, 95) if len(v) else np.nan)

                    centres = 0.5*(edges[1:] + edges[:-1])
                    use = count > 10
                    #use = count > 1

                    np.save("Merr_stats_Beamweighted_50_SNR10.npy", np.asarray([centres, mean, median, std, count, p5, p16, p84, p95]))

                    plt.figure(figsize=[6,5], dpi=300)
                    plt.plot(centres[use], mean[use], color='blue', label='mean', linestyle='--')
                    plt.plot(centres[use], median[use], color='black', label='median')
                    plt.fill_between(centres[use], p5[use], p95[use], alpha=0.3, color='lightgray',
                                    label='5th-95th percentile')
                    plt.fill_between(centres[use], p16[use], p84[use], alpha=0.3, color='gray',
                                    label='16th-84th percentile')
                    plt.xlabel('Redshift z')
                    plt.ylabel('fractional MHI error')
                    plt.yscale('log')
                    plt.legend()
                    #plt.show()
                    plt.savefig("MHI_err_medianmean_5yr_Beamweighted_log_Hz_trial50_SNR10.png")
                    plt.close()
                    

                    plt.figure(figsize=[6,5], dpi=300)
                    plt.plot(centres[use], mean[use], color='black', label='mean')
                    plt.plot(centres[use], median[use], color='blue', label='median')
                    plt.fill_between(centres[use], p5[use], p95[use], alpha=0.3, color='lightgray',
                                    label='5th-95th percentile')
                    plt.fill_between(centres[use], p16[use], p84[use], alpha=0.3, color='gray',
                                    label='16th-84th percentile')
                    plt.xlabel('Redshift z')
                    plt.ylabel('fractional MHI error')
                    plt.legend()
                    #plt.show()
                    plt.savefig("MHI_err_medianmean_5yr_Beamweighted_Hz_trial50_SNR10.png")
                    plt.close()

                    # plt.figure(figsize=[6,5], dpi=300)
                    # plt.plot(centres[use], mean[use], color='black', label='mean')
                    # plt.fill_between(centres[use], mean[use]-std[use], mean[use]+std[use], alpha=0.3, 
                    #                 color='gray', label='standard deviation')
                    # plt.xlabel('Redshift z')
                    # plt.ylabel('fractional MHI error')
                    # plt.ylim(0,0.5)
                    # plt.legend()
                    # plt.savefig("MHI_err_mean_5yr_radius_50_H0.png")

                    # plt.figure(figsize=[6,5], dpi=300)
                    # plt.plot(centres[use], median[use], color='black', label='median')
                    # plt.fill_between(centres[use], p16[use], p84[use], alpha=0.3, color='gray',
                    #                 label='16th-84th percentile')
                    # plt.xlabel('Redshift z')
                    # plt.ylabel('fractional MHI error')
                    # plt.yscale('log')
                    # plt.legend()
                    # plt.savefig("MHI_err_median_5yr_radius_log_50_H0.png")

                    # plt.figure(figsize=[6,5], dpi=300)
                    # plt.plot(centres[use], median[use], color='black', label='median')
                    # plt.fill_between(centres[use], p16[use], p84[use], alpha=0.3, color='gray',
                    #                 label='16th-84th percentile')
                    # plt.xlabel('Redshift z')
                    # plt.ylabel('fractional MHI error')
                    # plt.legend()
                    # plt.savefig("MHI_err_median_5yr_radius_50_H0.png")
                    #plt.show()

                # plt.figure()
                # grid = np.logspace(5,11.5,100000)
                # HIMF = schechter_fit_lg(grid, phi_s=phi_s, M_s=M_s, alpha=alpha)
                # plt.plot(np.log10(grid), HIMF)
                # plt.plot(np.log10(grid), HIMF_Jones2018(MHI=grid), color='black', linestyle='--')
                # phi[i][Counts[i] < 10] = np.nan
                # #phi_confusion[i][Counts_confusion[i] < 10] = np.nan
                # #print("phi is ", phi[i])
                # #print("Counts is ", Counts[i])
                # plt.scatter(bin_centers, phi[i], label='spectra without confusion', s=6)
                # #plt.scatter(bin_centers, phi_confusion[i], color='red', label='spectra with confusion', s=6)
                # plt.ylabel('$\phi(M_{HI})h_{70}^{-3}$[Mpc$^{-3}$ dex$^{-1}$]')
                # plt.xlabel('log($M_{HI}h^{2}_{70}/M_{\odot}$)')
                # #plt.xlim(10.3,11.3)
                # plt.yscale('log')
                # plt.legend()
                # plt.title('5 year obs, sigma=4, sigma_cut=6, Mass correct')
                # plt.show()
                # plt.savefig('Plots/HIMF_check_confusion.png')
                # plt.close()

                # plt.figure()
                # plt.step(bin_centers, Counts[0])
                # plt.yscale('log')
                # plt.show()
                # plt.close()
            
            end = time.time()
            print("Runtime is ", end-start, flush=True)

            np.save(f'phi_counts_1HIMF.npy', np.asarray([phi, Counts]))
            np.save(f'phi_counts_beamweighted_confusion.npy', np.asarray([phi_confusion, Counts_confusion]))

    #if rank==0: 


if __name__ == "__main__":
    #MonteCarlo_HIMF_parallel(trials=1001, zmin=0.0011, zmax=1, dec1=20, dec2=50, obs_year=1, Spectra=True, Plot=False)
    MonteCarlo_HIMF_parallel(trials=100, zmin=0.25, zmax=0.6, dec1=20, dec2=80, FluxCut=1, sigma=4, sigma_cut=6, confusionCorrect=False,
                             obs_year=5, Spectra=True, Plot=False, save=False, chooseHIMF=False, minW50=25, confusion=True)
    
    
