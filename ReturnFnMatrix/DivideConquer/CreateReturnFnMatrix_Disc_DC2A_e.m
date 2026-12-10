function Fmatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, n_d, n_z, n_e, d_gridvals, a1prime_grid, a2prime_grid, a1_grid, a2_grid, z_gridvals, e_gridvals, ReturnFnParamsCell, Level, Refine)
% Refine=1 at Level=1 collapses N_d into the N_a1prime row (useful when d is singular, e.g. inside a d2_c loop with special_n_d2=ones, so downstream can treat output like the _nod variant).
% Refine=1 at Level=2 keeps N_a1 and N_a2 as separate dims (useful for broadcasting an EV that has the level1iidiff axis as singleton).
% Refine=0 keeps the default shapes.


N_d=prod(n_d);
N_a1=length(a1_grid);
N_a2=size(a2_grid,1); % a2_grid can be N_a2-by-l_a2 gridvals: the standard endo states after the first, Kron'd together (a column when there is only one)
l_a2=size(a2_grid,2); % 1, 2 or 3 (two, three or four standard endo states in total)
N_z=prod(n_z);
N_e=prod(n_e);

l_d=length(n_d); % won't get here if l_d=0
l_z=length(n_z); % won't get here if l_z=0
l_e=length(n_e); % won't get here if l_e=0
if l_d>4
    error('Using GPU for the return fn does not allow for more than four of d variable (you have length(n_d)>4)')
end
if l_z>4
    error('Using GPU for the return fn does not allow for more than four of z variable (you have length(n_z)>4)')
end
if l_e>4
    error('Using GPU for the return fn does not allow for more than four of e variable (you have length(n_e)>4)')
end

if Level==1
    N_a1prime=length(a1prime_grid); % Because l_a=1
    a1prime_grid=shiftdim(a1prime_grid,-1);
elseif Level==2 || Level==3
    N_a1prime=size(a1prime_grid,2); % Because l_a=1
    % Level 3 has level 2 inputs but level 1 outputs, used for GI
% elseif Level==4
elseif Level==5 % Level 2 inputs, but for doing semiz without d1, so d2 is singular inside the loop over d2
    N_a1prime=size(a1prime_grid,1);
    a1prime_grid=shiftdim(a1prime_grid,-1); % extra -1 for the singular d2
end
N_a2prime=N_a2;

% The standard endo states after the first are Kron'd together into a2 (a2_grid is N_a2-by-l_a2 gridvals);
% each of them is a separate input to ReturnFn, all on the same (Kron'd a2) dimension.
if l_a2==1
    if l_e==1
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==2
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==3
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==4
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid,-2), shiftdim(a1_grid,-3), shiftdim(a2_grid,-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        end
    end
elseif l_a2==2 % three standard endo states
    if l_e==1
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==2
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==3
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==4
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        end
    end
elseif l_a2==3 % four standard endo states
    if l_e==1
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==2
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==3
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), ReturnFnParamsCell{:});
            end
        end
    elseif l_e==4
        if l_z==1
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==2
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==3
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        elseif l_z==4
            if l_d==1
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==2
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==3
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            elseif l_d==4
                Fmatrix=arrayfun(ReturnFn, d_gridvals(:,1),d_gridvals(:,2),d_gridvals(:,3),d_gridvals(:,4), a1prime_grid, shiftdim(a2prime_grid(:,1),-2), shiftdim(a2prime_grid(:,2),-2), shiftdim(a2prime_grid(:,3),-2), shiftdim(a1_grid,-3), shiftdim(a2_grid(:,1),-4), shiftdim(a2_grid(:,2),-4), shiftdim(a2_grid(:,3),-4), shiftdim(z_gridvals(:,1),-5), shiftdim(z_gridvals(:,2),-5), shiftdim(z_gridvals(:,3),-5), shiftdim(z_gridvals(:,4),-5), shiftdim(e_gridvals(:,1),-6), shiftdim(e_gridvals(:,2),-6), shiftdim(e_gridvals(:,3),-6), shiftdim(e_gridvals(:,4),-6), ReturnFnParamsCell{:});
            end
        end
    end
end

if Level==1 || Level==3 % For GI
    if Refine==0
        Fmatrix=reshape(Fmatrix,[N_d,N_a1prime,N_a2prime,N_a1,N_a2,N_z,N_e]);
    elseif Refine==1
        Fmatrix=reshape(Fmatrix,[N_d*N_a1prime,N_a2prime,N_a1,N_a2,N_z,N_e]); % collapse N_d into N_a1prime row
    end
elseif Level==2 || Level==4 || Level==5 % Level 5 = singular d2 inside d2_c loop
    if Refine==0
        Fmatrix=reshape(Fmatrix,[N_d*N_a1prime*N_a2prime,N_a1*N_a2,N_z,N_e]);
    elseif Refine==1
        Fmatrix=reshape(Fmatrix,[N_d*N_a1prime*N_a2prime,N_a1,N_a2,N_z,N_e]); % keep N_a1, N_a2 separate for broadcasting
    end
end



end
