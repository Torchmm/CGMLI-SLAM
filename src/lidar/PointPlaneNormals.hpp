#pragma once

#include <Eigen/Core>
#include <map>
#include <memory>
#include <cstdint>
#include <vector>

namespace ceres { class Manifold; class LossFunction; }
namespace cgmli::backend { struct FactorRecord; }
namespace cgmli::lidar {
struct PlaneMatch;
namespace detail {
struct PlaneLinearization;

// A borrowed view for a single solve pass. The full graph still owns each
// cost, robust loss, measurement id and gate decision, including during refits.
class PointPlaneNormals {
public:
    using Matrix=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
    struct Block {
        const double* values;
        int column,width;
        const ::ceres::Manifold* manifold;
    };
    // Only the online full-window path opts in. Factors must stay alive
    // until accumulate(). Snapshots never borrow graph parameter pointers.
    using Snapshot=std::shared_ptr<const PlaneLinearization>;
    void startIncremental(Snapshot previous) { history_=std::move(previous); incremental_=true; }
    Snapshot history() const { return history_; }
    size_t reused() const { return reused_; }
    size_t rebuilt() const { return rebuilt_; }
    bool add(const backend::FactorRecord&,Block pose,Block speed);
    size_t size() const { return count_; }
    // Export only rows that passed the direct-factor eligibility checks.
    template<class Visitor> bool visitGroups(Visitor visit) const {
        for(const auto& group:groups_) if(!visit(group.second.rows)) return false;
        return true;
    }
    // Add to the other CPU factors. A trial needs only the robust cost.
    bool accumulate(double& cost,Matrix* H=nullptr,Eigen::VectorXd* g=nullptr) const;
    // Marginalization also needs the robustified row norm (not twice the
    // nonlinear loss) for its prior information audit.
    bool addToPrior(double& cost,Eigen::MatrixXd& H,Eigen::VectorXd& g,double& squaredNorm) const;
private:
    template<class Dense> bool reduce(double&,Dense*,Eigen::VectorXd*,double*) const;
    struct Row { const PlaneMatch* match; const ::ceres::LossFunction* loss; const backend::FactorRecord* factor; };
    struct Group { Block pose,speed; std::vector<Row> rows; };
    std::map<int,Group> groups_;
    size_t count_=0;
    bool incremental_=false;
    mutable Snapshot history_;
    mutable size_t reused_=0,rebuilt_=0;
};
}
}
