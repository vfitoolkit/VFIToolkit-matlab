function Fmatrix=CreateReturnFnMatrix_Disc_DC2A_nod_noz(ReturnFn, a1prime_grid, a2prime_grid, a1_grid, a2_grid, ReturnFnParamsCell, Level)


N_a1=length(a1_grid);
N_a2=size(a2_grid,1); % a2_grid can be N_a2-by-l_a2 gridvals: the standard endo states after the first, Kron'd together (a column when there is only one)
l_a2=size(a2_grid,2); % 1, 2 or 3 (two, three or four standard endo states in total)

N_a1prime=size(a1prime_grid,1); % Because l_a=1
N_a2prime=N_a2;

% The standard endo states after the first are Kron'd together into a2 (a2_grid is N_a2-by-l_a2 gridvals);
% each of them is a separate input to ReturnFn, all on the same (Kron'd a2) dimension.
if l_a2==1
    Fmatrix=arrayfun(ReturnFn, a1prime_grid, shiftdim(a2prime_grid,-1), shiftdim(a1_grid,-2), shiftdim(a2_grid,-3), ReturnFnParamsCell{:});
elseif l_a2==2 % three standard endo states
    Fmatrix=arrayfun(ReturnFn, a1prime_grid, shiftdim(a2prime_grid(:,1),-1), shiftdim(a2prime_grid(:,2),-1), shiftdim(a1_grid,-2), shiftdim(a2_grid(:,1),-3), shiftdim(a2_grid(:,2),-3), ReturnFnParamsCell{:});
elseif l_a2==3 % four standard endo states
    Fmatrix=arrayfun(ReturnFn, a1prime_grid, shiftdim(a2prime_grid(:,1),-1), shiftdim(a2prime_grid(:,2),-1), shiftdim(a2prime_grid(:,3),-1), shiftdim(a1_grid,-2), shiftdim(a2_grid(:,1),-3), shiftdim(a2_grid(:,2),-3), shiftdim(a2_grid(:,3),-3), ReturnFnParamsCell{:});
end

if Level==1
    Fmatrix=reshape(Fmatrix,[N_a1prime,N_a2prime,N_a1,N_a2]);
elseif Level==2 % For level 2
    Fmatrix=reshape(Fmatrix,[N_a1prime*N_a2prime,N_a1*N_a2]);
end


end
