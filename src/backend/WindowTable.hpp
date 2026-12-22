#pragma once
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace cgmli { namespace backend {

// Sliding-window rows live in a contiguous arena. The small ordered index
// preserves iteration/reduction order even for out-of-order feature arrivals.
// Erase leaves a hole so that a whole eviction can be undone without shifting
// rows or allocating memory. Copies pack live rows in key order. Insertion
// may invalidate references: only use logical keys across structural edits.
// Ceres parameter blocks, which require stable addresses, stay outside.
template<class Key,class Value>
class WindowTable {
    using Row=std::pair<const Key,Value>;
    struct Index { Key key; size_t row; };
    std::vector<Index> index_;
    std::vector<std::optional<Row>> rows_;
    size_t size_=0;
    size_t position(const Key& key) const {
        if(index_.empty() || index_.back().key<key) return index_.size();
        return size_t(std::lower_bound(index_.begin(),index_.end(),key,
            [](const Index& i,const Key& k){return i.key<k;})-index_.begin());
    }
    void reserve(size_t n) { rows_.reserve(n); index_.reserve(n); }
    template<class V> void append(const Key& key,V&& value,size_t pos) {
        const size_t offset=rows_.size();
        rows_.emplace_back(std::in_place,key,std::forward<V>(value));
        try { index_.insert(index_.begin()+pos,Index{key,offset}); }
        catch(...) { rows_.pop_back(); throw; }
        ++size_;
    }
    template<bool ReadOnly> class Cursor {
        using Owner=std::conditional_t<ReadOnly,const WindowTable,WindowTable>;
        Owner* owner_=nullptr;
        size_t i_=0;
        friend class WindowTable;
        void skip() {
            while(i_<owner_->index_.size() && !owner_->rows_[owner_->index_[i_].row]) ++i_;
        }
        Cursor(Owner* owner,size_t i):owner_(owner),i_(i) { skip(); }
    public:
        using value_type=Row;
        using iterator_category=std::bidirectional_iterator_tag;
        using difference_type=std::ptrdiff_t;
        using reference=std::conditional_t<ReadOnly,const Row&,Row&>;
        using pointer=std::conditional_t<ReadOnly,const Row*,Row*>;
        Cursor()=default;
        reference operator*() const {return *owner_->rows_[owner_->index_[i_].row];}
        pointer operator->() const {return &**this;}
        Cursor& operator++() { ++i_; skip(); return *this; }
        Cursor& operator--() { do { --i_; } while(!owner_->rows_[owner_->index_[i_].row]); return *this; }
        Cursor operator++(int) { auto old=*this; ++*this; return old; }
        Cursor operator--(int) { auto old=*this; --*this; return old; }
        bool operator==(const Cursor& other) const { return i_==other.i_ && owner_==other.owner_; }
        bool operator!=(const Cursor& other) const { return !(*this==other); }
    };
    template<class Owner> static auto lookup(Owner* table,const Key& key) {
        const size_t pos=table->position(key);
        if(pos==table->index_.size() || key<table->index_[pos].key ||
            !table->rows_[table->index_[pos].row]) return table->end();
        return decltype(table->end())(table,pos);
    }
public:
    using iterator=Cursor<false>;
    using const_iterator=Cursor<true>;
    class node_type {
        friend class WindowTable;
        std::optional<std::pair<Key,Value>> saved_;
    public:
        node_type()=default;
        node_type(node_type&&)=default;
        node_type& operator=(node_type&&)=default;
        bool empty() const { return !saved_; }
        const Key& key() const { return saved_->first; }
        const Value& mapped() const { return saved_->second; }
    };
    WindowTable()=default;
    WindowTable(const WindowTable& src) {
        if(src.size_) reserve(src.size_+std::max<size_t>(1,src.size_/3));
        for(const auto& item:src) append(item.first,item.second,index_.size());
    }
    WindowTable(WindowTable&& src) noexcept { swap(src); }
    WindowTable& operator=(WindowTable src) noexcept { swap(src); return *this; }
    void swap(WindowTable& other) noexcept {
        rows_.swap(other.rows_); index_.swap(other.index_); std::swap(size_,other.size_);
    }
    size_t size() const {return size_;}
    bool empty() const {return !size_;}
    size_t storageSize() const {return rows_.size();}
    void clear() { rows_.clear(); index_.clear(); size_=0; }
    iterator begin() {return {this,0};}
    iterator end() {return {this,index_.size()};}
    const_iterator begin() const {return {this,0};}
    const_iterator end() const {return {this,index_.size()};}
    auto rbegin() {return std::make_reverse_iterator(end());}
    auto rend() {return std::make_reverse_iterator(begin());}
    auto rbegin() const {return std::make_reverse_iterator(end());}
    auto rend() const {return std::make_reverse_iterator(begin());}
    iterator lower_bound(const Key& key) {return {this,position(key)};}
    const_iterator lower_bound(const Key& key) const {return {this,position(key)};}
    iterator find(const Key& key) {return lookup(this,key);}
    const_iterator find(const Key& key) const {return lookup(this,key);}
    size_t count(const Key& key) const {return find(key)!=end();}
    Value& at(const Key& key) {
        auto it=find(key);
        if(it==end()) throw std::out_of_range("missing window row");
        return it->second;
    }
    const Value& at(const Key& key) const {
        auto it=find(key);
        if(it==end()) throw std::out_of_range("missing window row");
        return it->second;
    }
    Value& operator[](const Key& key) {
        auto it=find(key);
        if(it!=end()) return it->second;
        return emplace(key,Value{}).first->second;
    }
    template<class V> std::pair<iterator,bool> emplace(Key key,V&& value) {
        // Bound holes even for clients that never copy a rolling window.
        if(rows_.size()>size_+size_/2+64) {
            WindowTable packed(*this);
            swap(packed);
        }
        // The transaction can add one bridge after removing two IMU
        // intervals. Grow during staging, never while the graph is pinned.
        if(rows_.capacity()<rows_.size()+2)
            reserve(std::max<size_t>(8,rows_.size()+rows_.size()/2+2));
        return emplacePinned(key,std::forward<V>(value));
    }
    // While a journal is open only the merged IMU row may be appended.
    // Keep all detached slots until commit/rollback.
    template<class V> std::pair<iterator,bool> emplacePinned(Key key,V&& value) {
        const size_t pos=position(key);
        if(pos<index_.size() && !(key<index_[pos].key)) {
            auto& cell=rows_[index_[pos].row];
            if(cell) return {iterator(this,pos),false};
            cell.emplace(key,std::forward<V>(value));
            ++size_;
        } else append(key,std::forward<V>(value),pos);
        return {iterator(this,pos),true};
    }
    iterator erase(iterator it) {
        rows_[index_[it.i_].row].reset(); --size_;
        return ++it;
    }
    size_t erase(const Key& key) {
        auto it=find(key); if(it==end()) return 0;
        erase(it); return 1;
    }
    void erase(iterator it,iterator last) { while(it!=last) it=erase(it); }
    node_type extract(iterator it) {
        node_type node;
        node.saved_.emplace(it->first,std::move(it->second));
        erase(it);
        return node;
    }
    void insert(node_type&& node) {
        if(!node.empty() && emplacePinned(node.key(),std::move(node.saved_->second)).second)
            node.saved_.reset();
    }
};
} }
