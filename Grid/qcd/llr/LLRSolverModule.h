/*************************************************************************************

Grid physics library, www.github.com/paboyle/Grid

Source file: LLRSolverModule.h

Copyright (C) 2026

Author: Ryan Hill <Ryan.Hill@ed.ac.uk>
Author: Ilektra Christidi <ilektra.christidi@ucl.ac.uk>

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

See the full license in the file "LICENSE" in the top level distribution
directory
*************************************************************************************/
/*  END LEGAL */

#pragma once
#include <string>

#include <Grid/qcd/llr/LLRSolver.h>
#include <Grid/qcd/observables/hmc_observable.h>
#include <Grid/qcd/modules/ObservableModules.h>

NAMESPACE_BEGIN(Grid);

struct LLRCheckpointData : Serializable
/*! @brief Serializable checkpoint data for the LLR HMC workflow.
 *
 * Stores the trajectory number, the current constrained-action
 * parameter a, and the states of the Null and Robbins-Monro solvers.
 *
 * Both solver states are saved because Example_LLR uses two
 * independent LLR solver instances sharing the same constrained
 * gauge action.
 *
 * The trajectory number associates this state with the matching
 * gauge configuration and RNG checkpoint files.
 */
{
  GRID_SERIALIZABLE_CLASS_MEMBERS(
      LLRCheckpointData,
      int, trajectory,
      RealD, current_a,
      LLRSolverCheckpointState, null_solver,
      LLRSolverCheckpointState, rm_solver
  );
};

inline void LogLLRSolverUpdate(const LLRSolverUpdate &update,
			       const std::string &context)
{
  std::cout << GridLogMessage << "[LLRSolver" << context << "] trajectory: " << update.trajectory
            << ", iteration: " << update.iteration
            << ", mean action: " << update.mean_action
            << ", residual: " << update.residual
            << ", a: " << update.previous_a << " -> " << update.updated_a << std::endl;
}

template <class LLRSolver>
class LLRActionLogger : public HmcObservable<typename LLRSolver::Field> {

public:
  typedef typename LLRSolver::Field Field;
  
  LLRActionLogger(LLRSolver &solver) : solver_(solver) {}

  virtual void TrajectoryComplete(int trajectory, Field &U,
                                  GridSerialRNG &, GridParallelRNG &)
  {
    int previous_iteration = solver_.status().iteration;
    solver_.record_configuration(trajectory, U);
    report_update(previous_iteration);
  }

  virtual void TrajectoryComplete(int trajectory,
                                  ConfigurationBase<Field> &configuration,
                                  GridSerialRNG &, GridParallelRNG &,
                                  bool)
  {
    int previous_iteration = solver_.status().iteration;
    solver_.record_configuration(trajectory, configuration);
    report_update(previous_iteration);
  }

  std::vector<std::pair<int, RealD> > getMeanActionVector()
  {
    std::vector<std::pair<int, RealD> > out;
    out = mean_action_;
    return out;
  }

  std::vector<std::pair<int, RealD> > getAVector()
  {
    std::vector<std::pair<int, RealD> > out;
    out = a_;
    return out;
  }


private:
  LLRSolver &solver_;
  std::vector<std::pair<int, RealD> > mean_action_;
  std::vector<std::pair<int, RealD> > a_;

  void report_update(int previous_iteration)
  {
    LLRSolverStatus status = solver_.status();
    if (status.iteration == previous_iteration)
    {
      return;
    }

    LogLLRSolverUpdate(status.last_update, "");
    mean_action_.push_back(std::pair<int, RealD>(status.last_update.trajectory, status.last_update.mean_action));
    a_.push_back(std::pair<int, RealD>(status.last_update.trajectory, status.last_update.previous_a));
    std::cout << GridLogMessage << "[Action Parameters]" << std::endl;
    std::cout << solver_.action_.LogParameters();
  }
};



template <class LLRSolver>
class LLRSolverModule
  : public ObservableModule<LLRActionLogger<LLRSolver>, NoParameters> {
public:
  typedef typename LLRSolver::Field Field;

  typedef ObservableModule<LLRActionLogger<LLRSolver>, NoParameters> ObsBase;
  using ObsBase::ObsBase;

  LLRSolverModule(LLRSolver &solver): ObsBase(NoParameters()) {
    this->ObservablePtr.reset(new LLRActionLogger<LLRSolver>(solver));
  }
  
  virtual void initialize(){}
};



template <class NullSolver, class RMSolver>
class LLRCheckpointer : public HmcObservable<typename RMSolver::Field>
/*! @brief HMC observable for checkp*inting the LLR solver state.
 *
 * Saves the states of the Null and Robbins-Monro LLR solvers,
 * together with the current constrained-action parameter a.
 *
 * Checkpoints are written at the same trajectory interval as
 * the standard HMC gauge and RNG checkpointer.
 *
 * On restart, the corresponding LLR checkpoint is read and the
 * solver states and constrained-action parameter are restored.
 *
 * The class is registered as an HMC observable through
 * LLRCheckpointerModule.
 *
 * @tparam NullSolver The LLR solver using the Null updater
 * @tparam RMSolver The LLR solver using the Robbins-Monro updater
 */
{
public:
  typedef typename RMSolver::Field Field;

  LLRCheckpointer(NullSolver &null_solver,
                  RMSolver &rm_solver,
                  int save_interval,
                  const std::string &prefix = "ckpoint_llr")
      : null_solver_(null_solver),
        rm_solver_(rm_solver),
        save_interval_(save_interval),
        prefix_(prefix)
  {}

  // Required by HmcObservable
  virtual void TrajectoryComplete(
      int trajectory,
      Field &,
      GridSerialRNG &,
      GridParallelRNG &)
  {
    write_checkpoint(trajectory);
  }

  // This is the version used by the current HMC path
  virtual void TrajectoryComplete(
      int trajectory,
      ConfigurationBase<Field> &,
      GridSerialRNG &,
      GridParallelRNG &,
      bool)
  {
    write_checkpoint(trajectory);
  }

  // NEW: restore this observable's persistent LLR state
  void CheckpointRestore(int trajectory) override
  {
    std::ostringstream filename;
    filename << prefix_ << "." << trajectory;

    LLRCheckpointData checkpoint;

    XmlReader reader(filename.str());
    read(reader, "LLRCheckpoint", checkpoint);

    if (checkpoint.trajectory != trajectory)
    {
      std::cout << GridLogError
                << "LLR checkpoint trajectory mismatch: requested "
                << trajectory
                << ", file contains "
                << checkpoint.trajectory
                << std::endl;
      abort();
    }

    null_solver_.restore_state(restoreLLRSolverCheckpointState(checkpoint.null_solver));
    rm_solver_.restore_state(restoreLLRSolverCheckpointState(checkpoint.rm_solver));
    rm_solver_.action_.set_a(checkpoint.current_a);

    std::cout << GridLogMessage
              << "LLR checkpoint restored: "
              << filename.str()
              << ", trajectory=" << checkpoint.trajectory
              << ", a=" << checkpoint.current_a
              << ", RM iteration="
              << rm_solver_.status().iteration
              << ", RM remaining="
              << rm_solver_.status().trajectories_remaining_in_phase
              << std::endl;
  }

private:

  void write_checkpoint(int trajectory)
  {
    if ((trajectory % save_interval_) != 0)
      return;

    LLRCheckpointData checkpoint;

    checkpoint.trajectory = trajectory;
    checkpoint.current_a = rm_solver_.action_.parameters().a;

    checkpoint.null_solver = makeLLRSolverCheckpointState(null_solver_.status());
    checkpoint.rm_solver = makeLLRSolverCheckpointState(rm_solver_.status());

    std::ostringstream filename; filename << prefix_ << "." << trajectory;
    XmlWriter writer(filename.str());
    writer.setPrecision(17);

    write(writer, "LLRCheckpoint", checkpoint);

    std::cout << GridLogMessage
              << "LLR checkpoint written: "
              << filename.str()
              << std::endl;
  }

  NullSolver &null_solver_;
  RMSolver &rm_solver_;
  int save_interval_;
  std::string prefix_;
};



template <class NullSolver, class RMSolver>
class LLRCheckpointerModule : public ObservableModule<LLRCheckpointer<NullSolver, RMSolver>, NoParameters>
/*! @brief HMC observable module wrapping the LLR checkpointer.
 *
 * Provides the interface required to register LLRCheckpointer
 * with the Grid HMC resource manager.
 *
 * The module constructs and owns the LLRCheckpointer observable.
 * The observable itself performs checkpoint writing and restoration.
 *
 * @tparam NullSolver The LLR solver using the Null updater
 * @tparam RMSolver The LLR solver using the Robbins-Monro updater
 */
{
public:
  typedef LLRCheckpointer<NullSolver, RMSolver> Checkpointer;
  typedef ObservableModule<Checkpointer, NoParameters> ObsBase;

  LLRCheckpointerModule(
      NullSolver &null_solver,
      RMSolver &rm_solver,
      int save_interval,
      const std::string &prefix = "ckpoint_llr")
      : ObsBase(NoParameters())
  {
    this->ObservablePtr.reset(
        new Checkpointer(
            null_solver,
            rm_solver,
            save_interval,
            prefix));
  }
  virtual void initialize() {}
};

NAMESPACE_END(Grid);

