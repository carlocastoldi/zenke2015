/* 
* Copyright 2015 Friedemann Zenke
*
* This file is part of Auryn, a simulation package for plastic
* spiking neural networks.
* 
* Auryn is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
* 
* Auryn is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU General Public License for more details.
* 
* You should have received a copy of the GNU General Public License
* along with Auryn.  If not, see <http://www.gnu.org/licenses/>.
*/


#include "auryn.h"
#include "GlobalPFConnection.h"
#include "P11Connection.h"

#define N_EXEC_WEIGHTS 800

using namespace auryn;

namespace po = boost::program_options;
namespace mpi = boost::mpi;

int main(int ac, char* av[]) 
{

	string dir, file_prefix, stimfile, monfile, premonfile, recfile, prefile, infilename;
	char strbuf [255];

	int seed;
	double simtime, checkpoint_interval;
	double t_on_mean, t_off_mean, t_settle, sparseness_stim, chi;
	int preferred = -1; // no preferred pattern
	double eta;

	// neurons
	int size_e, size_i, size_stim;
	double tau_m_e, tau_a, delta_a, delta_b, tau_ampa_e, tau_gaba_e, tau_nmda_e, ampa_nmda_ratio_e;
	double tau_m_i, tau_thr_i, u_rest_i, u_reset_i, u_inh_i, tau_ampa_i, tau_gaba_i, tau_nmda_i;
	double ampa_nmda_ratio_i;

	// triplet STDP, EE and StimE
	double tau_d, tau_f, u0, tau_plus, tau_minus, tau_slow, tau_hom, delta;
	double beta, w_a, w_c, pot_strength, w_min, w_max, tau_cons, dt_cons;
	double kappa;

	// short-term plasticity, EI
	double tau_d_ei, tau_f_ei, u0_ei;

	// inhibitory plasticity, IE
	double tau_istdp, tau_H, target_rate, eta_i, rho, w_min_i, w_max_i;

	// connectivity
	double p_ee, w_ee, p_ei, w_ei, p_ie, w_ie, p_ii, w_ii;
	double w_stim;

	// stimulus
	double bgrate, scale;

	int errcode = 0;

	po::variables_map vm;
	try {
		// Model options are named after their path in the paryamls file, are in SI units and are used exactly as
		// defined in uLearn's docs/code_table1_equations.md. None has a default.
		po::options_description desc("Allowed options");
		desc.add_options()
			("help", "produce help message")
			("dir", po::value<string>(&dir)->required(), "output folder")
			("prefix", po::value<string>(&file_prefix)->required(), "prefix of the output files")
			("load", po::value<string>(&infilename), "prefix of the network state to start from; without it, a new network")
			("save", "save the network state at every checkpoint and at the end")
			("checkpoint_interval", po::value<double>(&checkpoint_interval)->required(), "seconds between checkpoints; 0: only at the end")
			("recfile", po::value<string>(&recfile), "StimE receptive fields (0/1 matrix, scaled by connectivity.StimE.initial_state.w)")
			("monfile", po::value<string>(&monfile), "patterns whose E cells are monitored; required with patterns")
			("premonfile", po::value<string>(&premonfile), "patterns whose Stim cells are monitored; required with patterns")
			("prefile", po::value<string>(&prefile), "patterns preloaded into EE and StimE")
			("chi", po::value<double>(&chi), "EE weight of the preloaded patterns; required with --prefile")
			("preferred", po::value<int>(&preferred), "index of a pattern shown more often than the others")
			("noconsolidation", "switches off consolidation")
			("noisp", "switches off inhibitory plasticity")
			("noisyweights", "random initial EE and StimE weights")
			("consolidateweights", "initialize weights as consolidated")

			("simulation.master_seed", po::value<int>(&seed)->required(), "wiring and stimulus spikes")
			("simulation.simtime", po::value<double>(&simtime)->required(), "")
			("populations.stim.params.patterns", po::value<string>(&stimfile)->required(), "pattern file, or none for background only")
			("populations.stim.params.t_on_mean", po::value<double>(&t_on_mean), "required with patterns")
			("populations.stim.params.t_off_mean", po::value<double>(&t_off_mean), "required with patterns")
			("populations.stim.params.t_settle", po::value<double>(&t_settle), "time before the first pattern; required with patterns")
			("connectivity.StimE.rule.params.sparseness", po::value<double>(&sparseness_stim), "random StimE; a new network needs this or --recfile")
			("global.eta", po::value<double>(&eta)->required(), "learning rate A of the triplet rule, used for both A3_plus and A2_minus; 0 switches plasticity off")
			("populations.exc.size", po::value<int>(&size_e)->required(), "")
			("populations.inh.size", po::value<int>(&size_i)->required(), "")
			("populations.stim.size", po::value<int>(&size_stim)->required(), "")
			("populations.exc.params.tau_m", po::value<double>(&tau_m_e)->required(), "")
			("populations.exc.params.tau_a", po::value<double>(&tau_a)->required(), "")
			("populations.exc.params.Delta_a", po::value<double>(&delta_a)->required(), "")
			("populations.exc.params.Delta_b", po::value<double>(&delta_b)->required(), "")
			("populations.exc.params.tau_ampa", po::value<double>(&tau_ampa_e)->required(), "")
			("populations.exc.params.tau_gaba", po::value<double>(&tau_gaba_e)->required(), "")
			("populations.exc.params.tau_nmda", po::value<double>(&tau_nmda_e)->required(), "")
			("populations.exc.params.ampa_nmda_ratio", po::value<double>(&ampa_nmda_ratio_e)->required(), "")
			("populations.inh.params.tau_m", po::value<double>(&tau_m_i)->required(), "")
			("populations.inh.params.tau_thr", po::value<double>(&tau_thr_i)->required(), "")
			("populations.inh.params.U_rest", po::value<double>(&u_rest_i)->required(), "")
			("populations.inh.params.U_reset", po::value<double>(&u_reset_i)->required(), "")
			("populations.inh.params.U_inh", po::value<double>(&u_inh_i)->required(), "")
			("populations.inh.params.tau_ampa", po::value<double>(&tau_ampa_i)->required(), "")
			("populations.inh.params.tau_gaba", po::value<double>(&tau_gaba_i)->required(), "")
			("populations.inh.params.tau_nmda", po::value<double>(&tau_nmda_i)->required(), "")
			("populations.inh.params.ampa_nmda_ratio", po::value<double>(&ampa_nmda_ratio_i)->required(), "")
			("synapses.OrchestratedConnection.traces.tau_d", po::value<double>(&tau_d)->required(), "")
			("synapses.OrchestratedConnection.traces.tau_f", po::value<double>(&tau_f)->required(), "")
			("synapses.OrchestratedConnection.traces.U0", po::value<double>(&u0)->required(), "resting value and jump of u")
			("synapses.OrchestratedConnection.traces.tau_plus", po::value<double>(&tau_plus)->required(), "")
			("synapses.OrchestratedConnection.traces.tau_minus", po::value<double>(&tau_minus)->required(), "")
			("synapses.OrchestratedConnection.traces.tau_slow", po::value<double>(&tau_slow)->required(), "")
			("synapses.OrchestratedConnection.traces.tau_hom", po::value<double>(&tau_hom)->required(), "")
			("synapses.OrchestratedConnection.params.delta_weight", po::value<double>(&delta)->required(), "")
			("synapses.OrchestratedConnection.params.beta", po::value<double>(&beta)->required(), "")
			("synapses.OrchestratedConnection.params.w_a", po::value<double>(&w_a)->required(), "")
			("synapses.OrchestratedConnection.params.w_c", po::value<double>(&w_c)->required(), "")
			("synapses.OrchestratedConnection.params.P", po::value<double>(&pot_strength)->required(), "")
			("synapses.OrchestratedConnection.params.w_min", po::value<double>(&w_min)->required(), "")
			("synapses.OrchestratedConnection.params.w_max", po::value<double>(&w_max)->required(), "")
			("synapses.OrchestratedConnection.params.tau_cons", po::value<double>(&tau_cons)->required(), "")
			("synapses.OrchestratedConnection.params.dt_cons", po::value<double>(&dt_cons)->required(), "rounded to whole timesteps")
			("synapses.OrchestratedConnection.params.k", po::value<double>(&kappa)->required(), "")
			("synapses.STPConnection.traces.tau_d", po::value<double>(&tau_d_ei)->required(), "")
			("synapses.STPConnection.traces.tau_f", po::value<double>(&tau_f_ei)->required(), "")
			("synapses.STPConnection.traces.U0", po::value<double>(&u0_ei)->required(), "resting value and jump of u")
			("synapses.GlobalPFConnection.traces.tau_stdp", po::value<double>(&tau_istdp)->required(), "")
			("synapses.GlobalPFConnection.params.tau_H", po::value<double>(&tau_H)->required(), "")
			("synapses.GlobalPFConnection.params.target_rate", po::value<double>(&target_rate)->required(), "")
			("synapses.GlobalPFConnection.params.eta", po::value<double>(&eta_i)->required(), "")
			("synapses.GlobalPFConnection.params.rho", po::value<double>(&rho)->required(), "offset of the presynaptic term")
			("synapses.GlobalPFConnection.params.w_min", po::value<double>(&w_min_i)->required(), "")
			("synapses.GlobalPFConnection.params.w_max", po::value<double>(&w_max_i)->required(), "")
			("connectivity.EE.rule.params.sparseness", po::value<double>(&p_ee)->required(), "")
			("connectivity.EE.initial_state.w", po::value<double>(&w_ee)->required(), "")
			("connectivity.EI.rule.params.sparseness", po::value<double>(&p_ei)->required(), "")
			("connectivity.EI.initial_state.w", po::value<double>(&w_ei)->required(), "")
			("connectivity.IE.rule.params.sparseness", po::value<double>(&p_ie)->required(), "")
			("connectivity.IE.initial_state.w", po::value<double>(&w_ie)->required(), "")
			("connectivity.II.rule.params.sparseness", po::value<double>(&p_ii)->required(), "")
			("connectivity.II.initial_state.w", po::value<double>(&w_ii)->required(), "")
			("connectivity.StimE.initial_state.w", po::value<double>(&w_stim)->required(), "")
			("populations.stim.params.bgrate", po::value<double>(&bgrate)->required(), "")
			("populations.stim.params.scale", po::value<double>(&scale)->required(), "")
		;

		const int style = po::command_line_style::default_style & ~po::command_line_style::allow_guessing;
		po::store(po::parse_command_line(ac, av, desc, style), vm);
		if (vm.count("help")) {
			std::cout << desc << "\n";
			return 0;
		}
		po::notify(vm);

		if (stimfile == "none") stimfile = "";
		if (!stimfile.empty()) {
			const char * needed[] = {"populations.stim.params.t_on_mean", "populations.stim.params.t_off_mean",
				"populations.stim.params.t_settle", "monfile", "premonfile"};
			for (int i = 0 ; i < 5 ; ++i)
				if (!vm.count(needed[i])) throw po::error(string("with patterns, --")+needed[i]+" is required");
		}
		const bool random_stim = vm.count("connectivity.StimE.rule.params.sparseness");
		if (infilename.empty() && random_stim == !recfile.empty())
			throw po::error("a new network needs either --recfile or --connectivity.StimE.rule.params.sparseness");
		if (!prefile.empty() && !vm.count("chi")) throw po::error("--prefile requires --chi");
	}
	catch(std::exception& e) {
		std::cerr << "error: " << e.what() << "\n";
		return 1;
	}

	const bool save = vm.count("save");
	const bool consolidation = !vm.count("noconsolidation");
	const bool isp_active = !vm.count("noisp");
	const bool noisy_initial_weights = vm.count("noisyweights");
	const bool consolidate_initial_weights = vm.count("consolidateweights");

	auryn_init( ac, av, dir, "sim_ulearn", file_prefix );
	sys->set_master_seed(seed);
	logger->set_logfile_loglevel(VERBOSE);
	
	//log params
	for (po::variables_map::const_iterator it = vm.begin() ; it != vm.end() ; ++it) {
		const boost::any & v = it->second.value();
		if (v.type() == typeid(double)) logger->parameter(it->first, boost::any_cast<double>(v));
		else if (v.type() == typeid(int)) logger->parameter(it->first, boost::any_cast<int>(v));
		else if (v.type() == typeid(string) && !boost::any_cast<string>(v).empty()) logger->parameter(it->first, boost::any_cast<string>(v));
		else logger->parameter(it->first, string("on"));
	}

	AIF2Group * neurons_e = new AIF2Group(size_e);
	// AIFSclGroup * neurons_e = new AIFSclGroup(size);
	// neurons_e->randomize_state_vector_gauss("scaling_weight",1.0,0.2,2351);
	// neurons_e->set_eta(eta); // exc scaling
	// neurons_e->set_kappa(alpha); // exc scaling


	neurons_e->dg_adapt1  = delta_a;
	neurons_e->dg_adapt2  = delta_b;

	// AIFGroup * neurons_e = new AIFGroup(size);
	// neurons_e->dg_adapt1  = 0.1;
	// neurons_e->random_adapt(1,1);

	// IFGroup * neurons_e = new IFGroup(size);

	// IF2Group * neurons_e = new IF2Group(size);
	neurons_e->set_tau_mem(tau_m_e);
	neurons_e->set_tau_adapt(tau_a);
	neurons_e->set_tau_ampa(tau_ampa_e);
	neurons_e->set_tau_gaba(tau_gaba_e);
	neurons_e->set_tau_nmda(tau_nmda_e);
	neurons_e->set_ampa_nmda_ratio(ampa_nmda_ratio_e);

	IFGroup * neurons_i2 = new IFGroup(size_i);
	neurons_i2->set_tau_mem(tau_m_i);
	neurons_i2->set_tau_thr(tau_thr_i);
	neurons_i2->u_rest = u_rest_i;
	neurons_i2->u_reset = u_reset_i;
	neurons_i2->u_inh_rev = u_inh_i;
	neurons_i2->set_tau_ampa(tau_ampa_i);
	neurons_i2->set_tau_gaba(tau_gaba_i);
	neurons_i2->set_tau_nmda(tau_nmda_i);
	neurons_i2->set_ampa_nmda_ratio(ampa_nmda_ratio_i);


	StimulusGroup * stimgroup;
	sprintf(strbuf, "%s/%s.%d.stimtimes", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	string stimtimefile = strbuf;
	// stimgroup is initialized here. If stimfile is empty no patterns are loaded
	// and it acts simply as PoissonGroup
	stimgroup = new StimulusGroup(size_stim,stimtimefile);
	if (!stimfile.empty()) {
		stimgroup->set_mean_on_period(t_on_mean);
		stimgroup->set_mean_off_period(t_off_mean);
	}
	stimgroup->binary_patterns = true;
	stimgroup->scale = scale;
	stimgroup->background_rate = bgrate;
	stimgroup->background_during_stimulus = true;
	// stimgroup->randomintensities = true;
	stimgroup->seed(seed);





	P11Connection * con_ee;
	con_ee = new P11Connection(neurons_e,neurons_e,
			w_ee,p_ee,
			eta,
			kappa,
			w_max
			);
	con_ee->set_transmitter(AMPA);
	con_ee->set_name("EE");
	con_ee->set_weight_a(w_a); 
	con_ee->set_weight_c(w_c); 
	con_ee->consolidation_active = consolidation;
	con_ee->pot_strength = pot_strength;
	logger->parameter("pot_strength",con_ee->pot_strength);
	if ( noisy_initial_weights ) 
		con_ee->random_data(w_ee,w_ee);
	if ( consolidate_initial_weights )
		con_ee->consolidate();
	// con_ee->random_data(w_ee,w_ee);
	// con_ee->consolidate();
	// STP parameters 
	con_ee->set_tau_d(tau_d);
	con_ee->set_tau_f(tau_f);
	con_ee->set_ujump(u0);
	con_ee->set_urest(u0);
	con_ee->set_tau_stdp(tau_plus,tau_minus,tau_slow);
	con_ee->set_consolidation_times(tau_cons,dt_cons);
	con_ee->set_beta(beta);
	con_ee->delta = delta;
	con_ee->set_min_weight(w_min);
	con_ee->set_tau_hom(tau_hom);
	// con_ee->sparse_set_data(0.01,weight_c);
	// con_ee->w_min = 0.01;
	//
	





	// SparseConnection * con_ei2 = new SparseConnection(neurons_e,neurons_i2,wei,sparseness,GLUT);
	// SparseConnection * con_ei2 = new SparseConnection(neurons_e,neurons_i2,wei,sparseness,GLUT);
	STPConnection * con_ei2 = new STPConnection(neurons_e,neurons_i2,w_ei,p_ei,GLUT);
	con_ei2->set_tau_d(tau_d_ei);
	con_ei2->set_tau_f(tau_f_ei);
	con_ei2->set_ujump(u0_ei); // also the resting value in STPConnection

	// P11Connection * con_ei2 = NULL;
	// con_ei2 = new P11Connection( neurons_e, neurons_i2,
	// 	3*wei,sparseness,
	// 	eta,
	// 	kappa, // supposedly deprecated
	// 	wmax,
	// 	GLUT
	// 	);

	// con_ei2->set_weight_a(weight_a);
	// con_ei2->set_weight_c(weight_c);
	// con_ei2->set_tau_d(taud);
	// con_ei2->set_tau_f(tauf);
	// con_ei2->set_ujump(ujump);
	// con_ei2->set_urest(ujump);
	// con_ei2->set_beta(beta);
	// con_ei2->A2_minus = eta;
	// con_ei2->delta = raw_delta*eta;
	// con_ei2->set_min_weight(wmin);
	// con_ei2->set_name("E->I");

	// P11Connection * con_ei2 = new P11Connection(neurons_e,neurons_i2,
	// 		wei,sparseness,
	// 		eta,
	// 		alpha,
	// 		wmax
	// 		);
	// con_ei2->set_name("EI2");
	// con_ei2->set_tau_d(taud);
	// con_ei2->set_tau_f(tauf);
	// con_ei2->set_ujump(0.2);
	// con_ei2->set_urest(0.2);
	// con_ei2->set_beta(beta);
	// con_ei2->weight_a = weight_a;


	SparseConnection * con_i2i2 = new SparseConnection(neurons_i2,neurons_i2,w_ii,p_ii,GABA);
	// RateModulatedConnection * con_i2i2;
	// con_i2i2 = new RateModulatedConnection(neurons_i2,neurons_i2,
	// 		wii,sparseness,
	// 		GABA
	// 		);
	// con_i2i2->eta = geta;
	// con_i2i2->rate_target   = 3*alpha;
	// con_i2i2->rate_estimate = 3*alpha;
	// con_i2i2->random_data(wii,wii);
	con_i2i2->set_name("I2->I2");

	GlobalPFConnection * con_i2e;
	con_i2e = new GlobalPFConnection(neurons_i2,neurons_e,
			w_ie,p_ie,
			tau_H,
			eta_i,
			target_rate,
			w_max_i,
			GABA
			);
	con_i2e->set_name("I2E");
	con_i2e->set_min_weight(w_min_i);
	con_i2e->set_tau_stdp(tau_istdp);
	con_i2e->xi = rho;
	// con_i2e->set_eta(geta);
	// con_i2e->rate_target = alpha;
	// con_i2e->rate_estimate = alpha;
	// con_i2e->random_data(wie,wie);

	// External input
	// A receptive-field matrix or a loaded state replaces this wiring, so its density only matters for random StimE.
	const double p_stim = vm.count("connectivity.StimE.rule.params.sparseness") ? sparseness_stim : 0.05;
	P11Connection * con_stim_e = NULL;
	con_stim_e = new P11Connection( stimgroup, neurons_e,
		w_stim,p_stim,
		eta,
		kappa, // supposedly deprecated
		w_max,
		GLUT
		);


	con_stim_e->set_weight_a(w_a);
	con_stim_e->set_weight_c(w_c);
	con_stim_e->set_tau_d(tau_d);
	con_stim_e->set_tau_f(tau_f);
	con_stim_e->set_ujump(u0);
	con_stim_e->set_urest(u0);
	con_stim_e->set_tau_stdp(tau_plus,tau_minus,tau_slow);
	con_stim_e->set_consolidation_times(tau_cons,dt_cons);
	con_stim_e->set_beta(beta);
	con_stim_e->delta = delta;
	con_stim_e->set_min_weight(w_min);
	// con_stim_e->random_data(w_stim,w_stim);
	if ( noisy_initial_weights ) 
		con_stim_e->random_data(w_stim,w_stim);
	con_stim_e->set_name("Stim->E");
	con_stim_e->consolidation_active = consolidation;
	con_stim_e->pot_strength = pot_strength;
	con_stim_e->set_tau_hom(tau_hom);
	if ( consolidate_initial_weights )
		con_stim_e->consolidate();
	// con_stim_e->sparse_set_data(0.01,weight_c);
	// con_stim_e->consolidate();

	
	// External input
	// P11Connection * con_stim_i = NULL;
	// con_stim_i = new P11Connection( stimgroup, neurons_i2,
	// 	wext,sparseness_ext,
	// 	eta,
	// 	kappa, // supposedly deprecated
	// 	wmax,
	// 	GLUT
	// 	);

	// con_stim_i->set_weight_a(weight_a);
	// con_stim_i->set_weight_c(weight_c);
	// con_stim_i->random_data(wext,wext);
	// // con_stim_i->sparse_set_data(0.1,1.0);
	// con_stim_i->set_tau_d(taud);
	// con_stim_i->set_tau_f(tauf);
	// con_stim_i->set_ujump(ujump);
	// con_stim_i->set_urest(ujump);
	// con_stim_i->set_beta(beta);
	// con_stim_i->delta = raw_delta*eta;
	// con_stim_i->set_min_weight(wmin);
	// // con_stim_e->random_data(wext,wext);
	// con_stim_i->set_name("Stim->E");
	// // con_stim_e->random_data(wext,wext);


	if (!stimfile.empty()) {
		logger->msg("Setting up stimulus ...",PROGRESS,true);
		stimgroup->load_patterns(stimfile.c_str());
		stimgroup->set_next_action_time(t_settle);

		sprintf(strbuf, "%s/%s.%d.s.spk", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
		BinarySpikeMonitor * smon_s = new BinarySpikeMonitor( stimgroup, string(strbuf), size_stim );

		// gives the first 3 patterns half of the probability
		if ( preferred > 0 ) { 
			std::vector<double> dist = stimgroup->get_distribution();
			int r = preferred;
			for ( int i = 0 ; i < dist.size() ; ++i ) {
				if ( i == r ) 
					dist[i] = 1.0;
				else
					dist[i] = 1.0/dist.size();
			}
			stimgroup->set_distribution(dist);
		}

		sprintf(strbuf, "%s/%s.%d.wse", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
		new WeightStatsMonitor( con_stim_e, string(strbuf) );
	}


	// load if necessary
	if (!infilename.empty()) {
		logger->msg("Loading from file ...",PROGRESS,true);
		sys->load_network_state(infilename.c_str());
	}


		
	if ( !prefile.empty() && chi > 0.0 ) {
		con_ee->patterns_ignore_gamma = true;
		con_ee->load_patterns(prefile,chi);
		// con_ee->consolidate();
	}

	if ( !prefile.empty() && w_stim > 0.0 ) {
		con_stim_e->patterns_ignore_gamma = true;
		con_stim_e->load_patterns(prefile,w_stim,false);
		if ( consolidate_initial_weights )
			con_stim_e->consolidate();
	}

	sprintf(strbuf, "%s/%s.%d.wse", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	new WeightStatsMonitor( con_stim_e, string(strbuf) );

	if ( !recfile.empty() ) {
		con_stim_e->load_fragile_matrix(recfile); // TODO
		con_stim_e->scale_all(w_stim);
	}

	sprintf(strbuf, "%s/%s.%d.sse", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	WeightMonitor * wmon_s = new WeightMonitor( con_stim_e, string(strbuf), 1.0 ); 
	wmon_s->add_equally_spaced(50);
	if ( !monfile.empty() ) {
		sprintf(strbuf, "%s/%s.%d.pact", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
		PatternMonitor * patmon = new PatternMonitor( neurons_e, string(strbuf) , monfile.c_str(), 100);

		if ( !stimfile.empty() ) // 
			wmon_s->load_pattern_connections(stimfile,monfile,20,20,ASSEMBLIES_ONLY); // true for assemblies only
		else 
			wmon_s->load_pattern_connections(monfile,20,20,ASSEMBLIES_ONLY); // true for assemblies only
	}


	// sprintf(strbuf, "%s/%s.%d.sei", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	// WeightMonitor * wmon_ei = new WeightMonitor( con_ei2, 0, 100, strbuf, 1.0, DATARANGE); 
	
	sprintf(strbuf, "%s/%s.%d.see", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	WeightMonitor * wmon = new WeightMonitor( con_ee, string(strbuf), 1.0); 
	wmon->add_equally_spaced(50);

	if ( !monfile.empty() ) 
		wmon->load_pattern_connections(monfile,10,10,ASSEMBLIES_ONLY); // true for assemblies only

	sprintf(strbuf, "%s/%s.%d.hom", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	StateMonitor * stmon_hom = new StateMonitor( con_ee->hom, 12, string(strbuf), 1 ); 

	sprintf(strbuf, "%s/%s.%d.mem", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	VoltageMonitor * stmon_mem = new VoltageMonitor( neurons_e, 3, string(strbuf) ); 
	stmon_mem->record_for(10); // stops recording after 10s

	sprintf(strbuf, "%s/%s.%d.imem", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	VoltageMonitor * stmon_imem = new VoltageMonitor( neurons_i2, 3, string(strbuf) ); 
	stmon_imem->record_for(10); // stops recording after 10s

	// sprintf(strbuf, "%s/%s.%d.si1e", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	// WeightMonitor * wmon_i1e = new WeightMonitor( con_i1e, string(strbuf) ); 
	// wmon_i1e->add_equally_spaced(50);

	sprintf(strbuf, "%s/%s.%d.si2e", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	WeightMonitor * wmon_i2e = new WeightMonitor( con_i2e, string(strbuf) ); 
	wmon_i2e->add_equally_spaced(50);


	// sprintf(strbuf, "%s/%s.%d.ipe", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	// WeightMonitor * wmon_ise = new WeightMonitor( con_se_inh, 0, 100, strbuf, 1.0, DATARANGE); 

	// sprintf(strbuf, "%s/%s.%d.sii", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	// WeightMonitor * wmon_ii = new WeightMonitor( con_ii, 0, 100, strbuf, 1.0, DATARANGE); 
	
	sprintf(strbuf, "%s/%s.%d.wee", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	new WeightStatsMonitor( con_ee, string(strbuf) );

	sprintf(strbuf, "%s/%s.%d.wi2e", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	new WeightStatsMonitor( con_i2e, string(strbuf) );

	if ( !monfile.empty() ) {
		sprintf(strbuf, "%s/%s.%d.wprec", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
		WeightPatternMonitor * wpmon = new WeightPatternMonitor( con_ee, string(strbuf), 60 );
		wpmon->load_patterns(monfile);
	}

	if ( !premonfile.empty() && !monfile.empty() ) {
		sprintf(strbuf, "%s/%s.%d.wpin", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
		WeightPatternMonitor * wpmon = new WeightPatternMonitor( con_stim_e, string(strbuf), 60 );
		wpmon->load_pre_patterns(premonfile);
		wpmon->load_post_patterns(monfile);
	}

	// sprintf(strbuf, "%s/%s.%d.wi1e", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	// new WeightStatsMonitor( con_i1e, string(strbuf) );


	// sprintf(strbuf, "%s/%s.%d.wpe", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	// new WeightStatsMonitor( con_se, string(strbuf) );

	sprintf(strbuf, "%s/%s.%d.e.spk", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	BinarySpikeMonitor * smon_e = new BinarySpikeMonitor( neurons_e, string(strbuf), size_e );


	sprintf(strbuf, "%s/%s.%d.i2.spk", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	BinarySpikeMonitor * smon_i2 = new BinarySpikeMonitor( neurons_i2, string(strbuf), size_i );

	sprintf(strbuf, "%s/%s.%d.e.prate", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	PopulationRateMonitor * pmon_e = new PopulationRateMonitor( neurons_e, string(strbuf), 0.1 );


	sprintf(strbuf, "%s/%s.%d.i2.prate", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	PopulationRateMonitor * pmon_i2 = new PopulationRateMonitor( neurons_i2, string(strbuf), 0.1 );

	RateChecker * chk = new RateChecker( neurons_e , -1 , 20. , 0.1);


	if ( eta > 0 ) {
		con_ee->stdp_active = true;
		con_stim_e->stdp_active = true;
		con_i2e->stdp_active = true;
	} else {
		con_ee->stdp_active = false;
		con_stim_e->stdp_active = false;
		con_i2e->stdp_active = false;
	}

	con_i2e->stdp_active = isp_active;


	logger->msg("Main simtime ...",PROGRESS,true);
	sys->set_output_dir(dir);
	{
		double elapsed = 0.0;
		double interval = (checkpoint_interval > 0.0) ? checkpoint_interval : simtime;
		while ( elapsed < simtime && errcode == 0 ) {
			double chunk = (interval < simtime-elapsed) ? interval : simtime-elapsed;
			if (!sys->run(chunk,false))
				errcode = 1;
			elapsed += chunk;
			if ( save ) {
				logger->msg("Saving checkpoint ...",PROGRESS,true);
				sprintf(strbuf, "%s_ckpt_%08.0f", file_prefix.c_str(), elapsed);
				sys->save_network_state(string(strbuf));
				if ( elapsed >= simtime ) {
					// also save under the plain prefix, so --load <prefix> from a
					// later phase keeps working exactly like it did in sim_rc_p11
					sys->save_network_state(file_prefix);
				}
			}
		}
	}

	logger->msg("Writing connectivity matrices ...",PROGRESS,true);
	sprintf(strbuf, "%s/%s.%d.ee.wmat", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	con_ee->write_to_file(strbuf);

	sprintf(strbuf, "%s/%s.%d.i2e.wmat", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
    con_i2e->write_to_file(strbuf);

	sprintf(strbuf, "%s/%s.%d.ext.wmat", dir.c_str(), file_prefix.c_str(), sys->mpi_rank() );
	con_stim_e->write_to_file(strbuf);

	if (errcode) auryn_abort(errcode);

	logger->msg("Freeing ...",PROGRESS,true);
	auryn_free();

	return errcode;

}

// --- Notes for future work ---
// - Not exposed, because the values are private in Auryn or fixed there: E neurons' U_rest, U_inh, thresholds and tau_b;
//   I neurons' thr_rest and dthr; U_exc; dt. A2_minus always equals A3_plus (global.eta).
// - Initial values that are fixed in the classes: STPConnection starts at u=0.01 and P11Connection at u=0.2, whatever U0 is;
//   P11Connection's rate trace starts at 1200, i.e. 1200/tau_hom Hz.
